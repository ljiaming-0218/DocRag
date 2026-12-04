import logging
from pathlib import Path

from config import (
    ANALYSIS_LLM_API_KEY,
    ANALYSIS_LLM_BASE_URL,
    ANALYSIS_LLM_MODEL,
    ANSWER_LLM_API_KEY,
    ANSWER_LLM_BASE_URL,
    ANSWER_LLM_MODEL,
    CHROMA_DIR,
    LEGACY_CHROMA_ENABLED,
    MILVUS_URI,
    REWRITE_LLM_API_KEY,
    REWRITE_LLM_BASE_URL,
    REWRITE_LLM_MODEL,
    UPLOAD_DIR,
)
from stores.database import ping_database


logger = logging.getLogger("uvicorn.error")


def ensure_runtime_directories() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if LEGACY_CHROMA_ENABLED:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def is_directory_ready(path: Path) -> bool:
    return path.exists() and path.is_dir()


def is_llm_configured() -> bool:
    required_values = [
        REWRITE_LLM_API_KEY,
        REWRITE_LLM_BASE_URL,
        REWRITE_LLM_MODEL,
        ANSWER_LLM_API_KEY,
        ANSWER_LLM_BASE_URL,
        ANSWER_LLM_MODEL,
    ]

    if ANALYSIS_LLM_MODEL:
        required_values.extend((ANALYSIS_LLM_API_KEY, ANALYSIS_LLM_BASE_URL))
    return all(
        isinstance(value, str) and value.strip()
        for value in required_values
    )


async def check_readiness() -> dict:
    checks = {}

    try:
        mongodb_ready = await ping_database()
        checks["mongodb"] = "ok" if mongodb_ready else "failed"
    except Exception:
        logger.exception("readiness_check_failed dependency=mongodb")
        checks["mongodb"] = "failed"

    if LEGACY_CHROMA_ENABLED:
        checks["chroma_directory"] = "ok" if is_directory_ready(CHROMA_DIR) else "failed"
    else:
        checks["milvus_config"] = "ok" if MILVUS_URI else "failed"

    checks["upload_directory"] = (
        "ok" if is_directory_ready(UPLOAD_DIR) else "failed"
    )

    checks["llm_config"] = (
        "ok" if is_llm_configured() else "failed"
    )

    ready = all(
        status == "ok"
        for status in checks.values()
    )

    return {
        "status": "ready" if ready else "not_ready",
        "checks": checks,
    }
