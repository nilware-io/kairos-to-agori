#!/usr/bin/env python3
"""Content-address the model weights of a build: every assets/**/*.safetensors becomes
<name>.<sha256>.safetensors and assets/manifest.json maps the plain name to it (file, sha256, bytes).
The page fetches the manifest (no-cache) and the weights by their hashed names (cacheable forever).

    python3 hash_assets.py <dist dir>
MIT license.
"""
import hashlib
import json
import sys
from pathlib import Path

dist = Path(sys.argv[1])
assets = dist / "assets"
files = {}
for p in sorted(assets.rglob("*.safetensors")):
    rel = p.relative_to(assets).as_posix()
    if len(p.stem.split(".")) > 1 and len(p.stem.split(".")[-1]) == 64:
        continue                                  # already hashed (NO_BUILD re-run)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    sha = h.hexdigest()
    q = p.with_name(f"{p.stem}.{sha}{p.suffix}")
    p.rename(q)
    files[rel] = {"file": q.relative_to(assets).as_posix(), "sha256": sha, "bytes": q.stat().st_size}
    print(f"{rel} -> {q.name}")
man = assets / "manifest.json"
if man.exists() and not files:
    print("already hashed"); sys.exit(0)
man.write_text(json.dumps({"version": 1, "files": files}, indent=1))
