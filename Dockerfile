FROM node:22.16-alpine AS frontend-builder

WORKDIR /frontend
RUN corepack enable && corepack prepare pnpm@10.15.1 --activate
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build


FROM python:3.12-slim AS runtime

ARG INSTALL_RAG=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_URL=sqlite:////data/advisor.db \
    CORS_ORIGINS=http://localhost:8000

WORKDIR /app
COPY requirements.txt requirements-ai.txt requirements-rag.txt requirements-knowledge.txt ./
RUN pip install --no-cache-dir -r requirements-ai.txt \
    && if [ "$INSTALL_RAG" = "true" ]; then \
         pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu \
         && pip install --no-cache-dir -r requirements-rag.txt; \
       fi

COPY requirements-postgres.txt ./
RUN pip install --no-cache-dir -r requirements-postgres.txt

RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# Same uid as the host owner of the secret files, which stay readable by that owner only.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin advisor && mkdir -p /data
VOLUME ["/data"]
EXPOSE 8000
USER 1000:1000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-server-header"]
