# HNUE Academic Advisor

[![CI](https://github.com/Tbson123/hnue-academic-advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/Tbson123/hnue-academic-advisor/actions/workflows/ci.yml)

An AI academic advisor for students at Hanoi National University of Education (HNUE). Students ask questions in Vietnamese and get answers grounded in official documents, with tuition calculated by code rather than by the model.

![Chat screen](docs/images/chat.png)

> Screenshots use sample data. This is an independent student project and is not an official HNUE service.

## Features

- **Grounded chat:** answers cite verified sources and say so when the evidence is not enough.
- **Own routing model:** a fine-tuned Qwen3-8B model plans each turn, with Gemini as a fallback.
- **Hybrid document search:** BM25, dense retrieval and a reranker over Vietnamese documents.
- **Timetable:** paste a schedule or upload a photo, review it, then export to `.ics`.
- **Notices:** a background worker collects public notices from the university portal.
- **Accounts:** Google sign-in, password accounts, per-account quotas and per-chat consent for profile use.
- **Admin tools:** usage and cost statistics, answer feedback and account management.

| Timetable | Admin statistics |
|---|---|
| ![Timetable](docs/images/schedule.png) | ![Admin statistics](docs/images/admin-stats.png) |

## Tech stack

| Area | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, SQLAlchemy, Alembic |
| Frontend | React, TypeScript, Vite |
| Data | PostgreSQL, pgvector |
| AI | Qwen3-8B (fine-tuned), Gemini, `AITeamVN/Vietnamese_Embedding`, `BAAI/bge-reranker-v2-m3` |
| Operations | Docker Compose, GitHub Actions |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how a chat turn works.

## Measured results

| Measure | Result |
|---|---|
| Router, validation set | 81.89% (999 of 1,220) |
| Router, separate holdout set | 76.22% (266 of 349) |
| DPO experiment on the router | Not adopted: validation fell to 79.67% |
| Automated tests | 1,630 passed, 22 skipped |

The router has not reached the project's 98% goal. These figures measure the routing step only, not the quality of complete answers.

## Run it locally

You need Docker with Compose and OpenSSL.

```bash
git clone https://github.com/Tbson123/hnue-academic-advisor.git
cd hnue-academic-advisor
bash scripts/quickstart.sh
```

Open <http://localhost:8000>. The admin username and password are in the generated `.env` file.

To use other ports, run `APP_PORT=8080 POSTGRES_PORT=15433 bash scripts/quickstart.sh`.

### What works out of the box

| Feature | Without extra setup |
|---|---|
| Sign-in, accounts and admin screens | Works |
| Timetable from pasted text, `.ics` export | Works |
| AI answers and timetable from a photo | Add `GOOGLE_API_KEY` to `.env`, then run the script again |
| Google sign-in | Add `GOOGLE_OAUTH_CLIENT_ID` to `.env` |
| Document search | Not included: needs the document store and model services |
| University notices | Needs portal credentials |

The official document collection, trained model weights and all credentials are not part of this repository.

## Tests

```bash
pip install -r requirements-dev.txt -r requirements-postgres.txt -r requirements-knowledge.txt
PYTHONPATH=. python -m pytest
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
```

## Project layout

```text
app/          FastAPI backend, chat pipeline, tools and services
frontend/     React interface
alembic/      Database migrations
tests/        Automated tests
scripts/      Setup, backup and data tools
deploy/       Router serving scripts
docs/         Architecture notes and screenshots
```

## Limitations

- Curriculum and policy data are partial, so the app cannot confirm graduation eligibility.
- The app does not know real class openings and does not check timetable clashes.
- Chat state in memory limits the app to a single backend process.

## How this was built

I designed the product, set the requirements, ran the model experiments and tested the results. AI coding assistants wrote much of the code under my direction.

## License

[MIT](LICENSE). The HNUE name and logo belong to the university and are not covered by this license.
