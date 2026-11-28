#!/bin/sh
# Runs once at image build time WITH internet. Downloads the local embedding and reranker models
# into /opt/models so the container works offline at runtime.
set -e
mkdir -p /opt/models/embed /opt/models/rerank
python - <<'PY'
import os
from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
name = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
m = TextEmbedding(name, cache_dir="/opt/models/embed")
list(m.embed(["warm up"]))
r = Ranker(cache_dir="/opt/models/rerank")
r.rerank(RerankRequest(query="warm up", passages=[{"id": 1, "text": "warm up"}]))  # first-use work baked into the image
print("models ready")
PY
