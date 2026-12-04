import asyncio
from config import APP_VERSION, BUILD_COMMIT, FRONTEND_DIR, LEGACY_CHROMA_ENABLED, MILVUS_URI, MINERU_EXECUTABLE

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from api_errors import (
    APIError,
    api_error_handler,
    request_validation_error_handler,
)

from contextlib import asynccontextmanager
from fastapi.responses import JSONResponse

from services.health_service import check_readiness, ensure_runtime_directories
from stores.user_store import create_user_indexes
from stores.database import close_database, connect_database
from stores.message_store import create_message_indexes
from stores.conversation_store import create_conversation_indexes
from stores.document_store import create_document_indexes
from stores.knowledge_base_store import create_knowledge_base_indexes
from stores.ingestion_job_store import create_ingestion_job_indexes
from services.ingestion_worker_loop import run_worker_loop
from harness.research_mongo_store import MongoResearchTaskStore

from services.pdf_review_index_service import create_indexes as create_review_index_indexes, run_index_worker
from services.milvus_runtime import close_local_servers
from services.pdf_review_service import create_indexes as create_pdf_review_indexes, run_review_worker

from routers.user_router import router as user_router
from routers.conversation_router import router as conversation_router
from routers.pdf_router import router as pdf_router
from routers.knowledge_base_router import router as knowledge_base_router
from routers.auth_router import router as auth_router
from routers.ingestion_job_router import router as ingestion_job_router
from routers.research_task_router import router as research_task_router
from routers.pdf_review_router import router as pdf_review_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    stop_worker = asyncio.Event()
    worker_task = None
    review_task = None
    review_index_task = None
    try:
        ensure_runtime_directories()
        await connect_database()
        await create_conversation_indexes()
        await create_message_indexes()
        await create_user_indexes()
        await create_document_indexes()
        await create_knowledge_base_indexes()
        if LEGACY_CHROMA_ENABLED:
            await create_ingestion_job_indexes()
        await app.state.research_task_store.create_indexes()
        await app.state.research_task_store.backfill_research_sessions()
        if MINERU_EXECUTABLE:
            await create_pdf_review_indexes()
            review_task = asyncio.create_task(run_review_worker(stop_worker))
        if MILVUS_URI:
            await create_review_index_indexes()
            review_index_task = asyncio.create_task(run_index_worker(stop_worker))
        if LEGACY_CHROMA_ENABLED:
            worker_task = asyncio.create_task(run_worker_loop(stop_worker))
        yield
    finally:
        stop_worker.set()
        try:
            if review_task is not None:
                review_task.cancel()
                await asyncio.gather(review_task, return_exceptions=True)
            if worker_task is not None:
                await worker_task
            if review_index_task is not None:
                await review_index_task
        finally:
            await asyncio.to_thread(close_local_servers)
            await close_database()


app = FastAPI(
    title="DocRAG Agent PDF 文献阅读助手",
    version=APP_VERSION,
    lifespan=lifespan,
)
app.state.research_task_store = MongoResearchTaskStore()

app.add_exception_handler(
    APIError,
    api_error_handler,
)
app.add_exception_handler(
    RequestValidationError,
    request_validation_error_handler,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(pdf_router)
app.include_router(conversation_router)
app.include_router(user_router)
app.include_router(knowledge_base_router)
app.include_router(auth_router)
if LEGACY_CHROMA_ENABLED:
    app.include_router(ingestion_job_router)
app.include_router(research_task_router)
app.include_router(pdf_review_router)

@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "docrag",
        "version": APP_VERSION,
        "build_commit": BUILD_COMMIT,
    }

@app.get("/ready")
async def readiness_check():
    result = await check_readiness()

    status_code = (
        200
        if result["status"] == "ready"
        else 503
    )

    return JSONResponse(
        status_code=status_code,
        content=result,
    )

app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)
