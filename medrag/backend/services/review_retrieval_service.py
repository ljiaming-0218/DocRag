from functools import lru_cache
import json
import logging
from time import perf_counter

from pymongo import MongoClient

from config import MILVUS_URI, MONGODB_DB_NAME, MONGODB_URI
from services import milvus_child_store as milvus
from services.pdf_review_service import reviews


logger = logging.getLogger(__name__)
ROUTE_LIMIT = 20


async def find_review_documents(user_id, *, document_id=None, kb_id=None, limit=100):
    if not MILVUS_URI:
        return []
    scope = {
        "user_id": user_id,
        "active_review_index.collection": milvus.MILVUS_COLLECTION,
        "active_review_index.generation_id": {"$exists": True},
    }
    if document_id is not None:
        scope["_id"] = document_id
    if kb_id is not None:
        scope["active_review_index.kb_id"] = kb_id
    cursor = reviews().find(
        scope, {"filename": 1, "source_sha256": 1, "active_review_index": 1},
    ).sort("active_review_index.activated_at", -1)
    rows = await (cursor.limit(limit) if limit is not None else cursor).to_list()
    return [{
        "_id": row["_id"], "user_id": user_id, "filename": row["filename"],
        "processing_status": "completed", "processing_stage": "completed",
        "indexed_at": row["active_review_index"]["activated_at"], "document_hash": row["source_sha256"],
        "review_index": row["active_review_index"],
    } for row in rows]


@lru_cache(maxsize=1)
def read_database():
    return MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3500)[MONGODB_DB_NAME]


def active_reviews(user_id, document_ids):
    if not MILVUS_URI:
        return []
    return list(read_database()["pdf_reviews"].find({
        "user_id": user_id, "_id": {"$in": document_ids},
        "active_review_index.collection": milvus.MILVUS_COLLECTION,
        "active_review_index.generation_id": {"$exists": True},
    }, {"active_review_index": 1, "filename": 1}))


def has_review_chunks(user_id, document_id, generation_id):
    scope = {"user_id": user_id, "document_id": document_id, "generation_id": generation_id}
    expression = " and ".join(f"{key} == {json.dumps(value)}" for key, value in scope.items())
    try:
        client = milvus.connect()
        try:
            client.load_collection(milvus.MILVUS_COLLECTION, timeout=milvus.MILVUS_TIMEOUT_SECONDS)
            rows = client.query(
                milvus.MILVUS_COLLECTION, filter=expression, output_fields=["parent_id"], limit=1,
                consistency_level="Strong", timeout=milvus.MILVUS_TIMEOUT_SECONDS,
            )
        finally:
            client.close()
        return bool(rows and read_database()["pdf_review_parent_chunks"].find_one(
            {**scope, "_id": rows[0]["parent_id"]}, {"_id": 1},
        ))
    except Exception as error:
        raise RuntimeError("Milvus research index unavailable") from error


def overview_candidates(user_id, document_ids, index_generations=None):
    candidates = []
    for row in active_reviews(user_id, document_ids):
        generation = row["active_review_index"]["generation_id"]
        expected = (index_generations or {}).get(row["_id"])
        if expected and generation != expected:
            continue
        first = read_database()["pdf_review_parent_chunks"].find_one(
            {"user_id": user_id, "document_id": row["_id"], "generation_id": generation},
            sort=[("position", 1)],
        )
        if first and first["source_anchors"]:
            candidates.append({
                "chunk_id": first["_id"], "文本块": first["text"], "距离": None,
                "元数据": {
                    "document_id": row["_id"], "filename": row["filename"],
                    "page_number": first["source_anchors"][0]["page"],
                    "chunk_index": first["position"], "source_anchors": first["source_anchors"],
                },
            })
    return candidates


def review_child_rankings(user_id, documents, query, vector, *, diagnostics=None):
    if not documents:
        return {}
    active = {row["_id"]: row["active_review_index"] for row in documents}
    pairs = [
        f"(document_id == {json.dumps(doc_id)} and generation_id == {json.dumps(index['generation_id'])})"
        for doc_id, index in active.items()
    ]
    scope = f"user_id == {json.dumps(user_id)} and ({' or '.join(pairs)})"
    output = ["chunk_id", "parent_id", "text", "document_id", "generation_id",
              "page_start", "page_end", "source_anchors"]

    client = milvus.connect()
    try:
        client.load_collection(milvus.MILVUS_COLLECTION, timeout=milvus.MILVUS_TIMEOUT_SECONDS)
        rankings = {}
        for name, value, metric in (("dense", vector, "COSINE"), ("sparse", query, "BM25")):
            if value is None:
                continue
            started = perf_counter()
            error_type = None
            try:
                hits = client.search(
                    milvus.MILVUS_COLLECTION, data=[value], anns_field=name, filter=scope,
                    search_params={"metric_type": metric}, output_fields=output, limit=ROUTE_LIMIT,
                    consistency_level="Strong", timeout=milvus.MILVUS_TIMEOUT_SECONDS,
                )[0]
            except Exception as error:
                error_type = type(error).__name__
                logger.warning("review_child_retrieval_failed route=%s error_type=%s", name, type(error).__name__)
                continue
            finally:
                if diagnostics is not None:
                    diagnostics[name] = {
                        "elapsed_ms": (perf_counter() - started) * 1000,
                        "error_type": error_type,
                    }
            rankings[name] = [
                dict(entity, chunk_id=entity.get("chunk_id") or hit.get("chunk_id") or hit.get("id"))
                for hit in hits if (entity := hit.get("entity"))
            ]
    finally:
        client.close()

    if not rankings:
        raise RuntimeError("Milvus child retrieval is unavailable")
    return rankings


def expand_review_parents(user_id, documents, candidates):
    """Keep the highest-ranked child and its citation for each review parent."""
    parent_ids = list(dict.fromkeys(row["parent_id"] for row in candidates if "parent_id" in row))
    if not parent_ids:
        return candidates

    active = {row["_id"]: row["active_review_index"] for row in documents}
    parents = {row["_id"]: row for row in read_database()["pdf_review_parent_chunks"].find({
        "_id": {"$in": parent_ids}, "user_id": user_id,
        "generation_id": {"$in": [index["generation_id"] for index in active.values()]},
    })}
    names = {row["_id"]: row.get("filename", row["_id"]) for row in documents}
    results = []
    seen_parents = set()
    for child in candidates:
        parent_id = child.get("parent_id")
        if parent_id is None:
            results.append(child)
            continue
        doc_id = child["document_id"]
        parent = parents.get(parent_id)
        if parent_id in seen_parents or not parent or doc_id not in active:
            continue
        if (parent["document_id"], parent["generation_id"], child["generation_id"]) != (
            doc_id, active[doc_id]["generation_id"], active[doc_id]["generation_id"],
        ):
            continue
        seen_parents.add(parent_id)
        results.append({
            **{field: child[field] for field in ("rrf_score", "retrieval_sources", "dense_rank", "sparse_rank")
               if field in child},
            "chunk_id": parent_id, "文本块": parent["text"], "rerank_text": child["text"], "距离": None,
            "元数据": {
                "user_id": user_id, "document_id": doc_id, "filename": names[doc_id], "page_number": child["page_start"],
                "page_start": child["page_start"], "page_end": child["page_end"], "chunk_index": parent["position"],
                "child_chunk_id": child["chunk_id"], "parent_id": parent_id,
                "source_anchors": child["source_anchors"], "section_path": parent["section_path"],
                "index_generation_id": parent["generation_id"],
            },
        })
    return results
