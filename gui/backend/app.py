"""Read-only local console for a repository.

Serves a small dashboard plus safe, read-only JSON endpoints. It never runs
repository code, never writes to the mounted repo, and refuses path traversal.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(os.environ.get("REPO_ROOT", "/repo")).resolve()
HERE = Path(__file__).resolve().parent.parent
FRONTEND = HERE / "frontend"

try:
    META = json.loads((HERE / "repo.json").read_text(encoding="utf-8"))
except Exception:  # pragma: no cover - defensive fallback
    META = {"name": REPO_ROOT.name, "description": "", "stack": [], "links": {}}

IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".tox", ".ruff_cache",
    "dist", "build", "target", ".next", ".cache",
}
TEXT_EXT = {
    ".md", ".markdown", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".c",
    ".h", ".cc", ".cpp", ".hpp", ".html", ".css", ".scss", ".sh", ".bash",
    ".mk", ".ino", ".v", ".sv", ".tf", ".go", ".rs", ".java", ".kt",
}
MAX_FILE_BYTES = 512_000
MAX_DOCS = 300

app = FastAPI(title=f"{META.get('name', 'Repository')} Console", version="1.0.0")


def _safe_path(rel: str) -> Path:
    if not rel or "\x00" in rel:
        raise HTTPException(status_code=400, detail="invalid path")
    candidate = (REPO_ROOT / rel).resolve()
    if candidate != REPO_ROOT and REPO_ROOT not in candidate.parents:
        raise HTTPException(status_code=403, detail="path outside repository")
    return candidate


def _walk(limit_depth: int | None = None):
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".git"))
        rel = Path(root).relative_to(REPO_ROOT)
        if limit_depth is not None and len(rel.parts) >= limit_depth:
            dirs[:] = []
        for name in sorted(files):
            if name.startswith("."):
                continue
            yield Path(root, name).relative_to(REPO_ROOT).as_posix()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "name": META.get("name", REPO_ROOT.name),
        "repo_root_present": REPO_ROOT.is_dir(),
        "version": META.get("version", "0.0.0"),
    }


@app.get("/api/meta")
def meta():
    return META


@app.get("/api/tree")
def tree(limit: int = Query(500, ge=1, le=2000)):
    files = []
    for rel in _walk(limit_depth=3):
        files.append(rel)
        if len(files) >= limit:
            break
    return {"root": REPO_ROOT.name, "count": len(files), "files": files}


@app.get("/api/docs")
def docs():
    out = []
    for rel in _walk():
        if rel.lower().endswith((".md", ".markdown", ".rst")):
            out.append(rel)
            if len(out) >= MAX_DOCS:
                break
    return {"count": len(out), "docs": out}


@app.get("/api/file")
def read_file(rel: str = Query(..., min_length=1, max_length=300)):
    path = _safe_path(rel)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    if path.suffix.lower() not in TEXT_EXT:
        raise HTTPException(status_code=415, detail="unsupported file type")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="file too large")
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"read failed: {exc}") from exc
    return {"path": rel, "size": path.stat().st_size, "content": content}


@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=100)):
    ql = q.lower()
    hits = []
    for rel in _walk():
        if ql in rel.lower():
            hits.append({"path": rel, "match": "path"})
            if len(hits) >= 100:
                break
    return {"query": q, "count": len(hits), "hits": hits}


@app.exception_handler(HTTPException)
async def http_exc(_request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


if FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="console")
