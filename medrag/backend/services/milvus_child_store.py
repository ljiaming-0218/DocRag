import json
import os
from pathlib import Path

from config import MILVUS_COLLECTION, MILVUS_TIMEOUT_SECONDS, MILVUS_TOKEN, MILVUS_URI


DENSE_DIMENSION = 1024
SCHEMA_VERSION = "DocRAG cleaned child v1 (BGE-M3 cosine, Jieba BM25)"
MAX_TEXT_BYTES = 65_535
SCOPE_FIELDS = ("user_id", "kb_id", "document_id", "generation_id", "cleaned_revision_id", "parent_id")
PAGE_FIELDS = ("page_start", "page_end")
ANALYZER = {"tokenizer": "jieba"}


def connect():
    from pymilvus import MilvusClient

    uri = MILVUS_URI
    options = {}
    if uri.lower().endswith(".db") and "://" not in uri:
        path = Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            from services.milvus_runtime import local_uri

            uri = os.environ.get("DOCRAG_SHARED_MILVUS_URI") or local_uri(
                path, MILVUS_TIMEOUT_SECONDS,
            )
            options["grpc_options"] = {"grpc.keepalive_time_ms": 120_000, "grpc.keepalive_permit_without_calls": 0}
    return MilvusClient(
        uri=uri, token=MILVUS_TOKEN, timeout=MILVUS_TIMEOUT_SECONDS, **options,
    )


def configure_collection(client):
    from pymilvus import DataType, Function, FunctionType

    collection = MILVUS_COLLECTION
    if not client.has_collection(collection, timeout=MILVUS_TIMEOUT_SECONDS):
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=SCHEMA_VERSION)
        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
        for field in SCOPE_FIELDS:
            schema.add_field(field, DataType.VARCHAR, max_length=128)
        for field in PAGE_FIELDS:
            schema.add_field(field, DataType.INT64)
        schema.add_field(
            "text", DataType.VARCHAR, max_length=MAX_TEXT_BYTES,
            enable_analyzer=True, analyzer_params=ANALYZER,
        )
        schema.add_field("source_anchors", DataType.JSON)
        schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIMENSION)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(
            name="text_bm25", function_type=FunctionType.BM25,
            input_field_names=["text"], output_field_names=["sparse"],
        ))
        client.create_collection(
            collection_name=collection, schema=schema, consistency_level="Strong",
            timeout=MILVUS_TIMEOUT_SECONDS,
        )
    description = client.describe_collection(collection, timeout=MILVUS_TIMEOUT_SECONDS)
    fields = {field["name"]: field for field in description["fields"]}
    expected_types = {
        **dict.fromkeys(("chunk_id", "text", *SCOPE_FIELDS), DataType.VARCHAR),
        **dict.fromkeys(PAGE_FIELDS, DataType.INT64),
        "dense": DataType.FLOAT_VECTOR,
        "sparse": DataType.SPARSE_FLOAT_VECTOR,
        "source_anchors": DataType.JSON,
    }
    text_params = fields.get("text", {}).get("params", {})
    analyzer = text_params.get("analyzer_params")
    if isinstance(analyzer, str):
        analyzer = json.loads(analyzer)
    has_bm25 = any(
        function["type"] == FunctionType.BM25 and function["input_field_names"] == ["text"]
        and function["output_field_names"] == ["sparse"]
        for function in description.get("functions", [])
    )
    if (
        {name: field["type"] for name, field in fields.items()} != expected_types
        or not fields["chunk_id"].get("is_primary")
        or description.get("auto_id")
        or int(fields["dense"]["params"].get("dim", 0)) != DENSE_DIMENSION
        or str(text_params.get("enable_analyzer")).lower() != "true"
        or analyzer != ANALYZER
        or not has_bm25
    ):
        raise ValueError("The configured Milvus collection has a different schema")

    indexes = client.prepare_index_params()
    existing = {}
    for name in client.list_indexes(collection, timeout=MILVUS_TIMEOUT_SECONDS):
        index = client.describe_index(collection, name, timeout=MILVUS_TIMEOUT_SECONDS)
        existing[index["field_name"]] = index["metric_type"]
    for field, kind, metric in (("dense", "AUTOINDEX", "COSINE"), ("sparse", "SPARSE_INVERTED_INDEX", "BM25")):
        if field not in existing:
            indexes.add_index(field_name=field, index_type=kind, metric_type=metric)
        elif existing[field] != metric:
            raise ValueError("The configured Milvus index has a different metric")
    if indexes:
        client.create_index(collection, indexes, timeout=MILVUS_TIMEOUT_SECONDS)
    client.load_collection(collection, timeout=MILVUS_TIMEOUT_SECONDS)


def save_children(client, rows):
    for row in rows:
        if len(row["text"].encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("Child chunk exceeds the Milvus text field limit")
        if len(json.dumps(row["source_anchors"], ensure_ascii=False).encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("Child chunk exceeds the Milvus source anchor field limit")
    result = client.upsert(MILVUS_COLLECTION, data=rows, timeout=MILVUS_TIMEOUT_SECONDS)
    if result.get("upsert_count") != len(rows):
        raise RuntimeError("Milvus acknowledged fewer rows than expected")


def verify_children(client, ids_and_parents, attributes):
    rows = client.get(
        MILVUS_COLLECTION, ids=list(ids_and_parents),
        output_fields=["chunk_id", "parent_id", *attributes],
        consistency_level="Strong", timeout=MILVUS_TIMEOUT_SECONDS,
    )
    if {row["chunk_id"]: row["parent_id"] for row in rows} != ids_and_parents or any(
        any(row[field] != value for field, value in attributes.items()) for row in rows
    ):
        raise RuntimeError("Milvus generation verification failed")


def delete_generation(client, user_id, document_id, generation_id):
    fields = {"user_id": user_id, "document_id": document_id, "generation_id": generation_id}
    expression = " and ".join(f"{field} == {json.dumps(value)}" for field, value in fields.items())
    client.delete(MILVUS_COLLECTION, filter=expression, timeout=MILVUS_TIMEOUT_SECONDS)
