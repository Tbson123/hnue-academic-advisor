from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from app.api.admin_accounts import router as admin_accounts_router
from app.api.answer_feedback import router as answer_feedback_router
from app.api.notifications import router as notification_router
from app.api.routes import public_router, router
from app.api.conversation_context import router as conversation_context_router
from app.core.config import get_settings
from app.core.database import Base, SessionLocal, engine
from app.core.security_headers import SecurityHeadersMiddleware
from app.data.seed import apply_confirmed_academic_policy, ensure_reference_curriculum
from app.services.auth import bootstrap_admin
from app.agents.session_store import session_store
from app.services.conversations import ConversationRepository, ConversationStorageError


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        ensure_reference_curriculum(db)
        apply_confirmed_academic_policy(db)
        bootstrap_admin(
            db,
            settings.app_admin_username,
            settings.app_admin_password.get_secret_value(),
        )
    session_store.persistence = ConversationRepository(SessionLocal)
    try:
        yield
    finally:
        session_store.persistence = None


settings = get_settings()
docs_enabled = settings.api_docs_enabled
app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan,
              docs_url="/docs" if docs_enabled else None, redoc_url="/redoc" if docs_enabled else None,
              openapi_url="/openapi.json" if docs_enabled else None)


@app.exception_handler(ConversationStorageError)
async def conversation_storage_error(_, exc):
    return JSONResponse(status_code=503, content={'detail': str(exc)})


app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(public_router)
app.include_router(router)
app.include_router(conversation_context_router)
app.include_router(notification_router)
app.include_router(admin_accounts_router)
app.include_router(answer_feedback_router)


frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {
            "name": settings.app_name,
            "docs": "/docs",
            "mode": "authenticated local app",
            "frontend": "Chạy npm run build trong thư mục frontend để phục vụ giao diện tại /",
        }
