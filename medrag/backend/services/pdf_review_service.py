"""Persistent review drafts and immutable cleaned PDF revisions."""

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4

import fitz
from pymongo import ReturnDocument

from config import MINERU_TIMEOUT_SECONDS, UPLOAD_DIR
from services.pdf_cleaning_parser import CLEANING_VERSION, PARSER_VERSION, normalize_blocks, parse_pdf
from services.pdf_parse_progress import elapsed_seconds, read_mineru_progress
from stores.database import get_database

logger = logging.getLogger(__name__)


def reviews():
    return get_database()["pdf_reviews"]


async def create_indexes() -> None:
    await reviews().create_index([("user_id", 1), ("created_at", -1)])
    await reviews().create_index([("status", 1), ("lease_until", 1), ("created_at", 1)])


def review_dir(review_id: str) -> Path:
    return UPLOAD_DIR / "pdf-reviews" / review_id


async def parse_progress(review: dict) -> dict | None:
    status = review["status"]
    if status not in {"queued", "parsing", "cleaning"}:
        return None
    now = datetime.now(timezone.utc)
    if status == "queued":
        return {"step": status}
    started = review.get("parse_started_at")
    if started is None and review.get("lease_until"):
        started = review["lease_until"] - timedelta(seconds=MINERU_TIMEOUT_SECONDS + 120)
    progress = {"step": status, "elapsed_seconds": elapsed_seconds(started, now)}
    if status == "parsing" and review.get("attempt_id"):
        log_path = review_dir(review["_id"]) / review["attempt_id"] / "mineru.log"
        progress.update(await asyncio.to_thread(read_mineru_progress, log_path, now))
    return progress


def write_snapshot(review_id: str, blocks: list[dict]) -> str:
    filename = f"{uuid4().hex}.json"
    path = review_dir(review_id) / filename
    payload = json.dumps(blocks, ensure_ascii=False).encode("utf-8")
    if len(payload) > 32 * 1024 * 1024:
        raise ValueError("清洗版本超过 32 MB")
    with path.open("xb") as stream:
        stream.write(payload)
    return filename


def read_snapshot(review_id: str, filename: str) -> list[dict]:
    return json.loads((review_dir(review_id) / filename).read_text(encoding="utf-8"))


def inspect_pdf(path: Path) -> int:
    with fitz.open(path) as pdf:
        if not pdf.is_pdf or pdf.needs_pass or pdf.page_count == 0:
            raise ValueError("PDF 无法读取或需要密码")
        return pdf.page_count


def render_page(path: Path, page_number: int) -> bytes:
    with fitz.open(path) as pdf:
        page = pdf[page_number - 1]
        scale = min(2, 1500 / max(page.rect.width, page.rect.height, 1))
        return page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")


def apply_review_edits(blocks: list[dict], edits: list[dict]) -> list[dict]:
    previous = {block["block_id"]: block for block in blocks}
    used = set()
    updated = []
    for edit in edits:
        source_ids = edit["block_ids"]
        if any(block_id not in previous or block_id in used for block_id in source_ids):
            raise ValueError("内容块不存在或重复提交")
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("内容块重复提交")
        used.update(source_ids)
        sources = [previous[block_id] for block_id in source_ids]
        if len(sources) > 1 and any(source["block_type"] == "table" for source in sources):
            raise ValueError("表格须独立编辑")
        updated.append({
            "block_id": source_ids[0],
            "block_type": edit["block_type"],
            "text": edit["text"],
            "table_html": edit["table_html"] if edit["block_type"] == "table" else "",
            "heading_level": (edit["heading_level"] or 1) if edit["block_type"] == "heading" else None,
            "excluded": edit["excluded"],
            "flags": list(dict.fromkeys(flag for source in sources for flag in source["flags"])),
            "source_anchors": [anchor for source in sources for anchor in source["source_anchors"]],
        })
    if used != previous.keys():
        raise ValueError("请通过排除操作删除内容块")
    return updated


async def run_parse_job() -> bool:
    now = datetime.now(timezone.utc)
    token = uuid4().hex
    job = await reviews().find_one_and_update(
        {"$or": [{"status": "queued"}, {"status": {"$in": ["parsing", "cleaning"]}, "lease_until": {"$lte": now}}]},
        {"$set": {
            "status": "parsing", "attempt_id": token, "parse_started_at": now,
            "lease_until": now + timedelta(seconds=MINERU_TIMEOUT_SECONDS + 120),
        }},
        sort=[("created_at", 1)],
        return_document=ReturnDocument.AFTER,
    )
    if job is None:
        return False

    review_id = job["_id"]
    owner = {"_id": review_id, "attempt_id": token, "status": "parsing"}
    directory = review_dir(review_id)
    output = directory / token
    snapshot = None
    stage = "parsing"
    try:
        output.mkdir()
        raw_blocks = await parse_pdf(directory / "source.pdf", output)
        changed = await reviews().update_one(owner, {"$set": {"status": "cleaning"}})
        if not changed.matched_count:
            return True
        stage = owner["status"] = "cleaning"
        blocks = await asyncio.to_thread(normalize_blocks, raw_blocks)
        if any(block["source_anchors"][0]["page"] > job["page_count"] for block in blocks):
            raise ValueError("MinerU page is outside the uploaded PDF")
        summary = {
            "blocks": len(blocks),
            "excluded": sum(block["excluded"] for block in blocks),
            "normalized": sum("cleaned_whitespace" in block["flags"] for block in blocks),
            "flagged": sum(any(flag.startswith("check_") for flag in block["flags"]) for block in blocks),
        }
        snapshot = await asyncio.to_thread(write_snapshot, review_id, blocks)
    except asyncio.CancelledError:
        await reviews().update_one(owner, {"$set": {"status": "queued"}})
        raise
    except Exception as error:
        logger.warning("pdf_review_parse_failed review_id=%s type=%s", review_id, type(error).__name__)
        if stage == "cleaning":
            code = "PDF_CLEANING_FAILED"
        elif isinstance(error, TimeoutError):
            code = "MINERU_TIMEOUT"
        elif isinstance(error, OSError):
            code = "MINERU_IO_ERROR"
        else:
            code = "MINERU_PARSE_FAILED"
        await reviews().update_one(owner, {"$set": {"status": "failed", "error_code": code}})
        return True

    fields = {
        "status": "review", "version": 1, "draft": snapshot, "parse_artifact": token,
        "parser_version": PARSER_VERSION, "cleaning_version": CLEANING_VERSION, "cleaning_summary": summary,
    }
    update = {"$set": fields}
    direct = job.get("direct_index")
    if direct is not None:
        from services.pdf_review_index_service import new_index_job

        revision_id = uuid4().hex
        revision = {
            "cleaned_revision_id": revision_id, "version": 1, "snapshot": snapshot,
            "reviewed_by": None, "publish_mode": "automatic", "published_at": datetime.now(timezone.utc),
        }
        fields.update({
            "status": "published", "cleaned_revision_id": revision_id,
            "index_job": new_index_job({**job, **fields}, revision, direct["kb_id"], direct["chunk_strategy"]),
        })
        update["$push"] = {"revisions": revision}
    result = await reviews().update_one(owner, update)
    if not result.modified_count:
        (directory / snapshot).unlink(missing_ok=True)
    return True


async def run_review_worker(stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            if await run_parse_job():
                continue
        except Exception:
            logger.exception("pdf_review_worker_failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=2)
        except TimeoutError:
            pass
