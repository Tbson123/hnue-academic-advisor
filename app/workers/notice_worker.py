from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime

from app.core.config import get_settings
from app.core.database import Base, SessionLocal, engine
from app.models import entities  # noqa: F401
from app.services.notifications import crawl_once, seconds_until_due

RETRY_SECONDS = 3600


def run_cycle() -> int:
    settings = get_settings()
    with SessionLocal() as db:
        try:
            result = crawl_once(db, settings)
            print(json.dumps({
                "timestamp": datetime.now(UTC).isoformat(),
                **result.__dict__,
            }, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(json.dumps({
                "timestamp": datetime.now(UTC).isoformat(),
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "message": str(exc)[:500],
            }, ensure_ascii=False))
            return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl thông báo Đào tạo HNUE")
    parser.add_argument("--once", action="store_true", help="Chạy một lần rồi thoát")
    args = parser.parse_args()
    Base.metadata.create_all(engine)
    if args.once:
        raise SystemExit(run_cycle())
    while True:
        # The schedule follows the last successful run, so a restart neither repeats nor skips a day.
        with SessionLocal() as db:
            delay = seconds_until_due(db, get_settings())
        if delay > 0:
            time.sleep(min(delay, RETRY_SECONDS))
        elif run_cycle() != 0:
            time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    main()
