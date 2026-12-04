import asyncio
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

import fitz
from fastapi import APIRouter, Depends, File, Form, Response, UploadFile
from pydantic import BaseModel, Field
from pymongo import ReturnDocument

from api_errors import APIError
from config import MINERU_EXECUTABLE
from dependencies.auth import get_current_user_id
from services.pdf_review_service import (
    apply_review_edits, inspect_pdf, parse_progress, read_snapshot, render_page, review_dir, reviews,
    write_snapshot,
)
from services.pdf_storage_service import write_validated_pdf_stream
from services import pdf_review_index_service
from stores.knowledge_base_store import find_knowledge_base_by_id


router = APIRouter(prefix="/pdf-reviews", tags=["pdf review"])
User = Annotated[str, Depends(get_current_user_id)]


class DraftVersion(BaseModel):
    version: int = Field(ge=1)


class PublishRequest(DraftVersion):
    confirmed: bool = False


class BlockEdit(BaseModel):
    block_ids: list[str] = Field(min_length=1)
    block_type: Literal["heading", "paragraph", "table", "figure", "formula", "other"]
    text: str = Field(max_length=2_000_000)
    table_html: str = Field(default="", max_length=2_000_000)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    excluded: bool = False


class DraftEdit(DraftVersion):
    blocks: list[BlockEdit] = Field(min_length=1, max_length=50_000)


class IndexRequest(BaseModel):
    cleaned_revision_id: str = Field(min_length=1, max_length=64)
    kb_id: str = Field(default="", max_length=128)
    chunk_strategy: Literal["standard", "semantic"] = "standard"


def public_review(review: dict) -> dict:
    return {
        "document_id": review["_id"],
        "filename": review["filename"],
        "page_count": review["page_count"],
        "status": review["status"],
        "version": review.get("version"),
        "error_code": review.get("error_code"),
        "cleaned_revision_id": review.get("cleaned_revision_id"),
        "cleaning_summary": review.get("cleaning_summary"),
        "direct_index": "direct_index" in review,
        "index_job": pdf_review_index_service.public_index(review)["job"],
        "has_active_index": bool(review.get("active_review_index")),
    }


async def owned_review(document_id: str, user_id: str) -> dict:
    review = await reviews().find_one({"_id": document_id, "user_id": user_id})
    if review is None:
        raise APIError(404, "PDF_REVIEW_NOT_FOUND", "未找到此清洗文档")
    return review


def version_conflict() -> APIError:
    return APIError(409, "PDF_REVIEW_VERSION_CONFLICT", "草稿版本或状态已变化，请重新载入")


@router.get("")
async def list_reviews(user_id: User) -> dict:
    cursor = reviews().find({"user_id": user_id}, {"revisions": 0}).sort("created_at", -1)
    documents = [{**public_review(row), "parse_progress": await parse_progress(row)} async for row in cursor]
    return {"enabled": bool(MINERU_EXECUTABLE), "documents": documents}


@router.post("", status_code=202)
async def upload_for_review(
    user_id: User, file: Annotated[UploadFile, File()],
    direct: Annotated[bool, Form()] = False,
) -> dict:
    if direct:
        raise APIError(422, "DIRECT_INDEX_REMOVED", "请完成人工核查并发布清洗版本后再建索引")
    if not MINERU_EXECUTABLE:
        raise APIError(503, "MINERU_NOT_CONFIGURED", "服务尚未配置 MinerU")
    document_id = uuid4().hex
    directory = review_dir(document_id)
    source = directory / "source.pdf"

    def save() -> tuple[str, int]:
        directory.mkdir(parents=True)
        try:
            stored = write_validated_pdf_stream(file.filename, file.file, source)
            return stored["document_hash"], inspect_pdf(source)
        except Exception:
            source.unlink(missing_ok=True)
            directory.rmdir()
            raise

    try:
        digest, page_count = await asyncio.to_thread(save)
    except (ValueError, fitz.FileDataError) as error:
        raise APIError(400, "INVALID_REVIEW_PDF", "请上传可读取且未加密的 PDF") from error
    review = {
        "_id": document_id, "user_id": user_id, "filename": (file.filename or "source.pdf")
        .replace("\\", "/").rsplit("/", 1)[-1],
        "source_sha256": digest, "page_count": page_count, "status": "queued",
        "created_at": datetime.now(timezone.utc), "revisions": [],
    }
    await reviews().insert_one(review)
    return public_review(review)


@router.get("/{document_id}")
async def get_review(document_id: str, user_id: User) -> dict:
    review = await owned_review(document_id, user_id)
    result = {**public_review(review), "parse_progress": await parse_progress(review)}
    if "draft" in review:
        result["blocks"] = await asyncio.to_thread(read_snapshot, document_id, review["draft"])
    return result


@router.get("/{document_id}/index")
async def get_index_status(document_id: str, user_id: User) -> dict:
    review = await owned_review(document_id, user_id)
    return pdf_review_index_service.public_index(review)


@router.post("/{document_id}/index")
async def index_published_revision(document_id: str, body: IndexRequest, user_id: User, response: Response) -> dict:
    review = await owned_review(document_id, user_id)
    error = pdf_review_index_service.configuration_error()
    if error:
        raise APIError(503, "REVIEW_INDEX_NOT_CONFIGURED", error)
    if body.kb_id:
        knowledge_base = await find_knowledge_base_by_id(body.kb_id)
        if knowledge_base is None or knowledge_base["user_id"] != user_id:
            raise APIError(404, "KNOWLEDGE_BASE_NOT_FOUND", "未找到此知识库")
    try:
        result, pending = await pdf_review_index_service.submit(
            review, body.cleaned_revision_id, body.kb_id, body.chunk_strategy,
        )
    except pdf_review_index_service.IndexConflict as error:
        raise APIError(409, "REVIEW_INDEX_CONFLICT", str(error)) from error
    response.status_code = 202 if pending else 200
    return result


@router.get("/{document_id}/pages/{page_number}")
async def get_page(document_id: str, page_number: int, user_id: User) -> Response:
    review = await owned_review(document_id, user_id)
    if not 1 <= page_number <= review["page_count"]:
        raise APIError(404, "PDF_PAGE_NOT_FOUND", "未找到此 PDF 页")
    png = await asyncio.to_thread(render_page, review_dir(document_id) / "source.pdf", page_number)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, no-store"})


@router.post("/{document_id}/retry", status_code=202)
async def retry_review(document_id: str, user_id: User) -> dict:
    if not MINERU_EXECUTABLE:
        raise APIError(503, "MINERU_NOT_CONFIGURED", "服务尚未配置 MinerU")
    await owned_review(document_id, user_id)
    result = await reviews().find_one_and_update(
        {"_id": document_id, "user_id": user_id, "status": "failed"},
        {"$set": {"status": "queued"}, "$unset": {"error_code": ""}},
        return_document=ReturnDocument.AFTER,
    )
    if result is None:
        raise version_conflict()
    return public_review(result)


@router.put("/{document_id}/draft")
async def save_draft(document_id: str, body: DraftEdit, user_id: User) -> dict:
    review = await owned_review(document_id, user_id)
    if review["status"] != "review" or review["version"] != body.version:
        raise version_conflict()
    blocks = await asyncio.to_thread(read_snapshot, document_id, review["draft"])
    try:
        updated = apply_review_edits(blocks, [block.model_dump() for block in body.blocks])
        snapshot = await asyncio.to_thread(write_snapshot, document_id, updated)
    except ValueError as error:
        raise APIError(422, "INVALID_REVIEW_DRAFT", str(error)) from error
    result = await reviews().find_one_and_update(
        {"_id": document_id, "user_id": user_id, "status": "review", "version": body.version},
        {"$set": {"draft": snapshot}, "$inc": {"version": 1}},
        return_document=ReturnDocument.AFTER,
    )
    if result is None:
        (review_dir(document_id) / snapshot).unlink(missing_ok=True)
        raise version_conflict()
    return {**public_review(result), "blocks": updated}


@router.post("/{document_id}/publish")
async def publish_review(document_id: str, body: PublishRequest, user_id: User) -> dict:
    review = await owned_review(document_id, user_id)
    for revision in review["revisions"]:
        if revision["version"] == body.version:
            return {"cleaned_revision_id": revision["cleaned_revision_id"]}
    if review["status"] != "review" or review["version"] != body.version:
        raise version_conflict()
    if not body.confirmed:
        raise APIError(422, "PDF_REVIEW_CONFIRMATION_REQUIRED", "请先确认已完成人工二次核查")

    blocks = await asyncio.to_thread(read_snapshot, document_id, review["draft"])
    if not any(not block["excluded"] and (block["text"].strip() or block["table_html"].strip())
               for block in blocks):
        raise APIError(422, "EMPTY_REVIEW", "请保留至少一个含正文或表格的内容块")
    revision = {
        "cleaned_revision_id": uuid4().hex, "version": body.version, "snapshot": review["draft"],
        "reviewed_by": user_id, "published_at": datetime.now(timezone.utc),
    }
    result = await reviews().update_one(
        {"_id": document_id, "user_id": user_id, "status": "review", "version": body.version},
        {"$push": {"revisions": revision},
         "$set": {"status": "published", "cleaned_revision_id": revision["cleaned_revision_id"]}},
    )
    if result.modified_count:
        return {"cleaned_revision_id": revision["cleaned_revision_id"]}
    review = await owned_review(document_id, user_id)
    for revision in review["revisions"]:
        if revision["version"] == body.version:
            return {"cleaned_revision_id": revision["cleaned_revision_id"]}
    raise version_conflict()


@router.post("/{document_id}/draft")
async def reopen_draft(document_id: str, body: DraftVersion, user_id: User) -> dict:
    await owned_review(document_id, user_id)
    result = await reviews().find_one_and_update(
        {"_id": document_id, "user_id": user_id, "status": "published", "version": body.version},
        {"$set": {"status": "review"}, "$inc": {"version": 1}},
        return_document=ReturnDocument.AFTER,
    )
    if result is None:
        raise version_conflict()
    return public_review(result)


@router.get("/{document_id}/revisions/{revision_id}")
async def get_revision(document_id: str, revision_id: str, user_id: User) -> dict:
    review = await owned_review(document_id, user_id)
    for revision in review["revisions"]:
        if revision["cleaned_revision_id"] == revision_id:
            break
    else:
        raise APIError(404, "CLEANED_REVISION_NOT_FOUND", "未找到此清洗版本")
    blocks = await asyncio.to_thread(read_snapshot, document_id, revision["snapshot"])
    return {
        "document_id": document_id, "cleaned_revision_id": revision_id,
        "source_sha256": review["source_sha256"], "parser_version": review["parser_version"],
        "cleaning_version": review["cleaning_version"], "reviewed_by": revision["reviewed_by"],
        "publish_mode": revision.get("publish_mode", "manual"),
        "published_at": revision["published_at"],
        "blocks": [
            {**block, "reading_order": index}
            for index, block in enumerate(block for block in blocks if not block["excluded"])
        ],
    }
