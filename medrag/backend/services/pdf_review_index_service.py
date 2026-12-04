import asyncio
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
from math import isfinite
from uuid import uuid4

from pymongo import ReturnDocument

from config import (
    EMBEDDING_API_BASE, EMBEDDING_API_KEY, EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIMENSION, EMBEDDING_MAX_RETRIES, EMBEDDING_MODEL, EMBEDDING_PROVIDER,
    EMBEDDING_TIMEOUT_SECONDS, MILVUS_COLLECTION, MILVUS_TIMEOUT_SECONDS, MILVUS_URI,
    VECTOR_WRITE_BATCH_SIZE,
)
from services import milvus_child_store as milvus
from services.embedding_service import get_embeddings
from services.parent_child_chunking import (
    BGE_M3_TOKENIZER_REVISION, CHILD_OVERLAP, CHILD_TOKENS, CHUNK_VERSION, PARENT_TOKENS,
    SEMANTIC_MAX_SIMILARITY, SEMANTIC_MIN_DROP, SEMANTIC_MIN_TOKENS, SEMANTIC_UNIT_TOKENS,
    SEMANTIC_VERSION, build_child_chunks, build_parent_chunks, load_tokenizer,
    semantic_breaks, semantic_sample_ranges,
)
from services.pdf_review_service import read_snapshot, reviews
from stores.database import get_database


logger = logging.getLogger(__name__)
LEASE_SECONDS = max(300, MILVUS_TIMEOUT_SECONDS * 10 + 60,
                    EMBEDDING_TIMEOUT_SECONDS * (EMBEDDING_MAX_RETRIES + 1) + 120)
VERIFICATION_BATCH = 100


class IndexConflict(ValueError):
    pass


def parents():
    return get_database()["pdf_review_parent_chunks"]


async def create_indexes():
    await reviews().create_index([
        ("index_job.status", 1), ("index_job.lease_until", 1), ("index_job.created_at", 1),
    ])
    await parents().create_index([("user_id", 1), ("document_id", 1), ("generation_id", 1)])


def configuration_error():
    if not MILVUS_URI or not MILVUS_COLLECTION:
        return "请先配置 MILVUS_URI 和 Milvus collection"
    if not EMBEDDING_API_BASE or not EMBEDDING_API_KEY:
        return "请先配置 Embedding 服务"
    if EMBEDDING_MODEL.casefold() != "baai/bge-m3" or EMBEDDING_DIMENSION not in (None, milvus.DENSE_DIMENSION):
        return "清洗索引需要 BAAI/bge-m3 和 1024 维向量"
    return None


def fingerprint(review, revision_id, kb_id, strategy="standard"):
    config = [
        review["source_sha256"], review["parser_version"], review["cleaning_version"],
        revision_id, kb_id, CHUNK_VERSION, PARENT_TOKENS, CHILD_TOKENS, CHILD_OVERLAP,
        BGE_M3_TOKENIZER_REVISION, EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_API_BASE,
        milvus.DENSE_DIMENSION, MILVUS_URI, MILVUS_COLLECTION, milvus.SCHEMA_VERSION,
    ]
    if strategy == "semantic":
        config.extend([SEMANTIC_VERSION, SEMANTIC_UNIT_TOKENS, SEMANTIC_MIN_TOKENS,
                       SEMANTIC_MAX_SIMILARITY, SEMANTIC_MIN_DROP])
    return sha256(json.dumps(config).encode("utf-8")).hexdigest()


def public_index(review):
    job = review.get("index_job")
    active = review.get("active_review_index")
    error = configuration_error()
    return {
        "enabled": error is None,
        "configuration_error": error,
        "job": {field: job[field] for field in (
            "job_id", "status", "stage", "cleaned_revision_id", "error_code", "chunk_strategy", "kb_id",
        ) if field in job} if job else None,
        "active": {"chunk_strategy": "standard", **active} if active else None,
    }


async def detach_index_from_knowledge_base(user_id: str, kb_id: str, document_id: str) -> bool:
    if not MILVUS_URI:
        return False
    collection = reviews()
    membership = {
        "_id": document_id,
        "user_id": user_id,
        "active_review_index.kb_id": kb_id,
        "active_review_index.collection": MILVUS_COLLECTION,
        "active_review_index.generation_id": {"$exists": True},
    }
    result = await collection.update_one(
        {**membership, "index_job.status": {"$nin": ["queued", "running"]}},
        {"$set": {"active_review_index.kb_id": ""},
         "$unset": {"active_review_index.fingerprint": ""}},
    )
    if result.modified_count:
        return True
    if await collection.find_one(membership, {"_id": 1}):
        raise IndexConflict("文档索引正在变更，请稍后再移除")
    return False


def new_index_job(review, revision, kb_id, strategy):
    revision_id = revision["cleaned_revision_id"]
    return {
        "job_id": uuid4().hex, "status": "queued", "stage": "queued",
        "cleaned_revision_id": revision_id, "snapshot": revision["snapshot"],
        "kb_id": kb_id, "chunk_strategy": strategy,
        "fingerprint": fingerprint(review, revision_id, kb_id, strategy),
        "created_at": datetime.now(timezone.utc),
    }


async def submit(review, revision_id, kb_id, strategy="standard"):
    if revision_id != review.get("cleaned_revision_id"):
        raise IndexConflict("请索引最新发布的清洗版本")
    revision = next((row for row in review["revisions"] if row["cleaned_revision_id"] == revision_id), None)
    if revision is None:
        raise IndexConflict("未找到已发布的清洗版本")
    expected = fingerprint(review, revision_id, kb_id, strategy)
    if review.get("active_review_index", {}).get("fingerprint") == expected:
        return public_index(review), False
    previous = review.get("index_job", {})
    if previous.get("status") in {"queued", "running"}:
        if previous["fingerprint"] == expected:
            return public_index(review), True
        raise IndexConflict("此文档已有索引任务在运行")

    job = new_index_job(review, revision, kb_id, strategy)
    result = await reviews().find_one_and_update(
        {"_id": review["_id"], "user_id": review["user_id"], "cleaned_revision_id": revision_id,
         "index_job.job_id": previous.get("job_id"),
         "index_job.status": {"$nin": ["queued", "running"]}},
        {"$set": {"index_job": job}}, return_document=ReturnDocument.AFTER,
    )
    if result is not None:
        return public_index(result), True
    current = await reviews().find_one({"_id": review["_id"], "user_id": review["user_id"]})
    if current and current.get("active_review_index", {}).get("fingerprint") == expected:
        return public_index(current), False
    if current and current.get("index_job", {}).get("fingerprint") == expected:
        return public_index(current), current["index_job"]["status"] in {"queued", "running"}
    raise IndexConflict("清洗版本或任务已变化，请刷新后重试")


async def update_stage(owner, stage):
    result = await reviews().update_one(owner, {"$set": {
        "index_job.stage": stage,
        "index_job.lease_until": datetime.now(timezone.utc) + timedelta(seconds=LEASE_SECONDS),
    }})
    if not result.matched_count:
        raise IndexConflict("Worker no longer owns this generation")


async def embed_checked(texts):
    vectors = await asyncio.to_thread(get_embeddings, texts)
    if len(vectors) != len(texts) or any(
        len(vector) != milvus.DENSE_DIMENSION or not all(isfinite(value) for value in vector)
        or not any(vector) for vector in vectors
    ):
        raise ValueError("Embedding must return finite, nonzero 1024-dimensional vectors")
    return vectors


async def detect_boundaries(prepared, tokenizer, owner):
    ranges = await asyncio.to_thread(semantic_sample_ranges, prepared, tokenizer)
    texts = {parent["_id"]: parent["text"] for parent, _, _ in prepared}
    units = [(parent_id, texts[parent_id][left:right].strip())
             for parent_id, windows in ranges.items() for left, right in windows]
    vectors = {parent_id: [] for parent_id in ranges}
    for offset in range(0, len(units), EMBEDDING_BATCH_SIZE):
        await update_stage(owner, "semantic_analysis")
        batch = units[offset:offset + EMBEDDING_BATCH_SIZE]
        for (parent_id, _), vector in zip(batch, await embed_checked([text for _, text in batch])):
            vectors[parent_id].append(vector)
    return await asyncio.to_thread(lambda: {
        parent_id: semantic_breaks(texts[parent_id], tokenizer, windows, vectors[parent_id])
        for parent_id, windows in ranges.items()
    })


async def remove_inactive(client, attributes):
    review = await reviews().find_one({"_id": attributes["document_id"], "user_id": attributes["user_id"]},
                                     {"active_review_index": 1})
    generation = attributes["generation_id"]
    if review and review.get("active_review_index", {}).get("generation_id") == generation:
        return
    try:
        await asyncio.to_thread(milvus.delete_generation, client, attributes["user_id"],
                                attributes["document_id"], generation)
    finally:
        await parents().delete_many(attributes)


async def run_once():
    now = datetime.now(timezone.utc)
    generation = uuid4().hex
    review = await reviews().find_one_and_update(
        {"$or": [
            {"index_job.status": "queued"},
            {"index_job.status": "running", "index_job.lease_until": {"$lte": now}},
        ]},
        {"$set": {"index_job.status": "running", "index_job.stage": "chunking",
                  "index_job.generation_id": generation, "index_job.lease_until": now + timedelta(seconds=LEASE_SECONDS)}},
        sort=[("index_job.created_at", 1)], return_document=ReturnDocument.BEFORE,
    )
    if review is None:
        return False

    job = review["index_job"]
    owner = {"_id": review["_id"], "index_job.status": "running", "index_job.generation_id": generation}
    scope = {
        "user_id": review["user_id"], "kb_id": job["kb_id"], "document_id": review["_id"],
        "generation_id": generation, "cleaned_revision_id": job["cleaned_revision_id"],
    }
    stage = "chunking"
    client = None
    writing_started = False
    strategy = job.get("chunk_strategy", "standard")
    try:
        if job["cleaned_revision_id"] != review.get("cleaned_revision_id"):
            raise IndexConflict("The published revision changed")
        if configuration_error() or job["fingerprint"] != fingerprint(review, job["cleaned_revision_id"], job["kb_id"], strategy):
            stage = "configuration"
            raise ValueError("Index configuration has changed")

        def split():
            blocks = read_snapshot(review["_id"], job["snapshot"])
            tokenizer = load_tokenizer()
            return build_parent_chunks(blocks, generation, tokenizer), tokenizer

        prepared, tokenizer = await asyncio.to_thread(split)
        boundaries = None
        if strategy == "semantic":
            stage = "semantic_analysis"
            await update_stage(owner, stage)
            boundaries = await detect_boundaries(prepared, tokenizer, owner)
        stage = "chunking"
        await update_stage(owner, stage)
        parent_rows, child_rows = await asyncio.to_thread(build_child_chunks, prepared, tokenizer, boundaries)
        if not child_rows:
            raise ValueError("Published revision has no indexable content")

        stage = "milvus_setup"
        await update_stage(owner, stage)
        client = await asyncio.to_thread(milvus.connect)
        await asyncio.to_thread(milvus.configure_collection, client)
        if job.get("generation_id"):
            try:
                await remove_inactive(client, {**scope, "generation_id": job["generation_id"]})
            except Exception as error:
                logger.warning("review_index_abandoned_cleanup_failed job_id=%s type=%s",
                               job["job_id"], type(error).__name__)

        stage = "writing"
        await update_stage(owner, stage)
        writing_started = True
        for offset in range(0, len(parent_rows), VECTOR_WRITE_BATCH_SIZE):
            await update_stage(owner, stage)
            batch = parent_rows[offset:offset + VECTOR_WRITE_BATCH_SIZE]
            await parents().insert_many([{**row, **scope} for row in batch])

        batch_size = min(EMBEDDING_BATCH_SIZE, VECTOR_WRITE_BATCH_SIZE)
        for offset in range(0, len(child_rows), batch_size):
            stage = "embedding"
            await update_stage(owner, stage)
            batch = child_rows[offset:offset + batch_size]
            vectors = await embed_checked([row["text"] for row in batch])

            stage = "writing"
            await update_stage(owner, stage)
            rows = []
            for row, vector in zip(batch, vectors):
                pages = [anchor["page"] for anchor in row["source_anchors"]]
                rows.append({**scope, **row, "dense": vector, "page_start": min(pages), "page_end": max(pages)})
            await asyncio.to_thread(milvus.save_children, client, rows)

        stage = "validating"
        await update_stage(owner, stage)
        stored_parents = await parents().count_documents(scope)
        if stored_parents != len(parent_rows):
            raise RuntimeError("MongoDB generation verification failed")
        for offset in range(0, len(child_rows), VERIFICATION_BATCH):
            await update_stage(owner, stage)
            expected = {row["chunk_id"]: row["parent_id"] for row in child_rows[offset:offset + VERIFICATION_BATCH]}
            await asyncio.to_thread(milvus.verify_children, client, expected, scope)

        stage = "activating"
        active = {
            "generation_id": generation, "cleaned_revision_id": job["cleaned_revision_id"],
            "kb_id": job["kb_id"], "chunk_strategy": strategy, "fingerprint": job["fingerprint"],
            "collection": MILVUS_COLLECTION,
            "parent_count": len(parent_rows), "child_count": len(child_rows),
            "activated_at": datetime.now(timezone.utc),
        }
        completed = await reviews().update_one(
            {**owner, "cleaned_revision_id": job["cleaned_revision_id"]},
            {"$set": {"active_review_index": active, "index_job.status": "completed", "index_job.stage": "completed"},
             "$unset": {"index_job.lease_until": ""}},
        )
        if not completed.matched_count:
            raise IndexConflict("The worker or the published revision changed")
    except Exception as error:
        code = "INDEX_SUPERSEDED" if isinstance(error, IndexConflict) else f"INDEX_{stage.upper()}_FAILED"
        logger.warning("review_index_failed job_id=%s stage=%s type=%s", job["job_id"], stage, type(error).__name__)
        try:
            await reviews().update_one(owner, {"$set": {
                "index_job.status": "failed", "index_job.stage": stage, "index_job.error_code": code,
            }, "$unset": {"index_job.lease_until": ""}})
        finally:
            if writing_started:
                try:
                    await remove_inactive(client, scope)
                except Exception as cleanup_error:
                    logger.warning("review_index_cleanup_failed job_id=%s type=%s",
                                   job["job_id"], type(cleanup_error).__name__)
    finally:
        if client is not None:
            await asyncio.to_thread(client.close)
    return True


async def run_index_worker(stop):
    while not stop.is_set():
        try:
            if await run_once():
                continue
        except Exception:
            logger.error("review_index_worker_iteration_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=2)
        except TimeoutError:
            pass
