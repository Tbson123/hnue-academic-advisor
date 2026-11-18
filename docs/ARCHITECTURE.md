# Architecture

## Components

| Component | Responsibility |
|---|---|
| React + TypeScript frontend | Chat, schedule, notices, settings and admin screens |
| FastAPI backend | Authentication, ownership checks, quotas and the chat pipeline |
| PostgreSQL + pgvector | Accounts, chat history, schedules, usage ledger and the document store |
| Notice worker | Reads public notices from the university portal once a day |
| Router service (optional) | Fine-tuned Qwen3-8B model that plans each turn |
| Embedding and reranker service (optional) | Document search models, served on a separate GPU host |
| Gemini | Planning fallback and wording of answers from verified evidence |

## Life of a chat turn

```mermaid
flowchart TD
    A[Question] --> B{Signed in, owns the chat,<br/>budget and quota left?}
    B -- No --> X[401 / 404 / 429]
    B -- Yes --> C[Router: Qwen3-8B]
    C -- Service or plan error --> D[Gemini routing fallback]
    C --> E{Route}
    D --> E
    E -- Conversation --> F[Reply]
    E -- Task --> G[Read-only Python tools]
    G --> H[Verifier checks sources and scope]
    H -- Evidence accepted --> I[Gemini words the answer]
    H -- Not enough evidence --> J[UNKNOWN or NEEDS_INPUT]
    I --> K[Structured AdvisorResponse saved to history]
    F --> K
    J --> K
```

The model never does the arithmetic and never invents a citation. Tuition is calculated in Python, and citations come from the evidence the verifier accepted.

## Chat tools

All four tools are read-only:

| Tool | Purpose |
|---|---|
| `search_official_documents` | Hybrid search over official documents |
| `list_knowledge_catalog` | Browse the document catalog |
| `calculate_tuition` | Tuition from published rates |
| `get_class_schedule` | The signed-in student's own timetable |

## Document search

BM25 and dense retrieval are merged with reciprocal rank fusion, then reranked with `BAAI/bge-reranker-v2-m3`. If a model or index is unavailable the search reports an error. It never silently falls back to a weaker mode, so an outage cannot look like "no such document".

## Accounts and quotas

| Account | Turns per rolling 24 hours |
|---|---|
| Google account verified on the university domain | 50 |
| Other Google accounts and password accounts | 5 |
| Admin | Unlimited |

Turns that fail because of a system error are returned to the user. An optional daily spending cap protects the whole app.

## Security

- Passwords are hashed with scrypt (N=2^17), and session tokens are stored only as SHA-256 hashes.
- Every chat, schedule and subscription is checked against its owner on the server.
- Repeated wrong passwords are limited per account and per client address.
- Containers run as a non-root user with a read-only filesystem and no Linux capabilities.
- Responses carry a Content Security Policy and other browser protection headers.
- Database backups are encrypted to a public key, so the daily job holds no secret.
