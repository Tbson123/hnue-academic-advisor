"""Serve pinned local retrieval models on loopback, through an SSH tunnel.

No model download, training, query logging or public network listener.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.knowledge_retrieval import LocalSentenceTransformer, LocalCrossEncoder


def gpu_usage():
    output = subprocess.check_output(["nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True)
    result = []
    for line in output.splitlines():
        uuid, pid, mib = [value.strip() for value in line.split(",")]
        if int(pid) == os.getpid():
            result.append({"gpu_uuid": uuid, "bytes": int(mib) * 1024 * 1024})
    if any(row["bytes"] > 8_000_000_000 for row in result):
        raise RuntimeError("GPU process memory exceeded 8 GB")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding", required=True, type=Path)
    parser.add_argument("--reranker", required=True, type=Path)
    parser.add_argument("--embedding-revision", required=True)
    parser.add_argument("--reranker-revision", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18739)
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    if not token:
        raise ValueError("Empty inference token")
    import torch
    from sentence_transformers import SentenceTransformer, CrossEncoder

    torch.set_num_threads(2)
    for index in (0, 1):
        total = torch.cuda.get_device_properties(index).total_memory
        # Leave headroom for CUDA context and allocations outside PyTorch.
        torch.cuda.set_per_process_memory_fraction(6 * 1024 ** 3 / total, index)
    embedder = LocalSentenceTransformer(args.embedding,
        model_id=f"AITeamVN/Vietnamese_Embedding:{args.embedding_revision}:fp16",
        max_tokens=1024, batch_size=1)
    embedder._model = SentenceTransformer(str(args.embedding), device="cuda:0",
        local_files_only=True, trust_remote_code=False,
        model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"})
    reranker = LocalCrossEncoder(args.reranker, batch_size=1)
    reranker._model = CrossEncoder(str(args.reranker), device="cuda:1", max_length=1024,
        local_files_only=True, trust_remote_code=False,
        model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"})
    reranker_id = (f"BAAI/bge-reranker-v2-m3:{args.reranker_revision}:fp16:"
                  f"{LocalSentenceTransformer._fingerprint(args.reranker)}:max_tokens=1024")
    embedder.encode(["Kiểm tra kết nối"])
    reranker.score("Kiểm tra", ["Kiểm tra kết nối"])
    manifest = {"embedding_model_id": embedder.model_id, "reranker_model_id": reranker_id,
        "dimensions": 1024, "max_tokens": 1024, "batch_size": 1,
        "precision": "float16", "allocator_limit_bytes_per_gpu": 6 * 1024 ** 3,
        "total_limit_bytes_per_gpu": 8_000_000_000, "pid": os.getpid()}
    manifest["startup_gpu_usage"] = gpu_usage()
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            return secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def do_GET(self):
            if not self.authorized():
                return self.send_json(401, {"error": "unauthorized"})
            if self.path != "/health":
                return self.send_json(404, {"error": "not_found"})
            return self.send_json(200, manifest | {"gpu_usage": gpu_usage()})

        def do_POST(self):
            if not self.authorized():
                return self.send_json(401, {"error": "unauthorized"})
            if self.path not in {"/encode", "/score"}:
                return self.send_json(404, {"error": "not_found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    raise ValueError("Invalid body length")
                data = json.loads(self.rfile.read(length))
                texts = data["texts"]
                if not isinstance(texts, list) or len(texts) > 32 or any(not isinstance(t, str) for t in texts):
                    raise ValueError("Invalid texts")
                expected_id = embedder.model_id if self.path == "/encode" else reranker_id
                if data.get("model_id") != expected_id:
                    return self.send_json(409, {"error": "model_identity_mismatch"})
                if self.path == "/encode":
                    values = embedder.encode(texts)
                else:
                    query = data["query"]
                    if not isinstance(query, str):
                        raise ValueError("Invalid query")
                    values = reranker.score(query, texts)
                gpu_usage()
                return self.send_json(200, {"model_id": expected_id, "values": values})
            except Exception as exc:
                print(json.dumps({"event": "inference_error", "type": type(exc).__name__}), flush=True)
                return self.send_json(500, {"error": "inference_failed"})

    print(json.dumps({"event": "ready", "port": args.port} | manifest), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
