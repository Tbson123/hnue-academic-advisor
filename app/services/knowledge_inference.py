"""Private inference client; vector identity is pinned by the operator."""
from __future__ import annotations

import json
from http.client import HTTPException
import math
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler


class RemoteKnowledgeModels:
    def __init__(self, url: str, embedding_id: str, reranker_id: str,
                 token_file: Path, timeout: float = 120):
        if not embedding_id or not reranker_id:
            raise ValueError("Inference cần identity của cả embedding và reranker")
        self.url = url.rstrip("/")
        self.model_id, self.reranker_id = embedding_id, reranker_id
        self.token = token_file.read_text().strip()
        if not self.token:
            raise ValueError("Inference token rỗng")
        self.timeout = timeout
        # This endpoint is on a private SSH tunnel, never the system HTTP proxy.
        self.opener = build_opener(ProxyHandler({}))

    def _request(self, path: str, model_id: str, payload: dict) -> list:
        request = Request(self.url + path, method="POST",
            data=json.dumps(payload | {"model_id": model_id}, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.token})
        # A brief network/tunnel blip or a restarting service must not end the student's turn: retry connection
        # errors and 429/5xx twice (0.5 s, 1.5 s), a timeout once. Auth/4xx, bad JSON and identity errors are final.
        timeouts = 0
        for attempt in range(3):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    result = json.load(response)
                break
            except (HTTPError, URLError, HTTPException, TimeoutError, OSError, ValueError) as exc:
                transient = (isinstance(exc, HTTPError) and (exc.code == 429 or exc.code >= 500)) or (
                    not isinstance(exc, (HTTPError, ValueError)))
                if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                    timeouts += 1
                    transient = transient and timeouts <= 1
                if not transient or attempt == 2:
                    # Do not include request text, headers, tokens or a remote error body.
                    raise RuntimeError("Không gọi được server embedding/reranker") from exc
                time.sleep((0.5, 1.5)[attempt])
        if not isinstance(result, dict) or result.get("model_id") != model_id:
            raise ValueError("Inference trả identity model khác cấu hình")
        values = result.get("values")
        if not isinstance(values, list):
            raise ValueError("Inference trả dữ liệu không hợp lệ")
        return values

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            values = self._request("/encode", self.model_id, {"texts": batch})
            if len(values) != len(batch):
                raise ValueError("Inference trả số vector không khớp")
            result.extend(values)
        try:
            vectors = [[float(value) for value in row] for row in result]
            if any(not row or len(row) != len(vectors[0]) or
                   not all(math.isfinite(value) for value in row) or
                   not math.isclose(sum(value * value for value in row), 1, abs_tol=0.01)
                   for row in vectors):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Inference trả vector không hợp lệ") from exc
        return vectors

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            values = self._request("/score", self.reranker_id, {"query": query, "texts": batch})
            try:
                values = [float(value) for value in values]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Inference trả score không hợp lệ") from exc
            if len(values) != len(batch) or not all(math.isfinite(value) for value in values):
                raise ValueError("Inference trả score không hợp lệ")
            scores.extend(values)
        return scores
