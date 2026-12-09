# RHS-DL-Development Console

Local, read-only web console for this repository: a FastAPI backend plus a
dependency-free single-page frontend. It lists documents and files, previews
text, and reports health. It never executes repository code, writes to the
repository, or calls external services.

## Run with Docker

```bash
docker compose -f gui/docker-compose.yml up --build -d
# open http://127.0.0.1:18106
docker compose -f gui/docker-compose.yml down
```

The repository is mounted read-only at `/repo`; only `gui/` is baked into the
image.

## Run the smoke tests

```bash
python -m pip install -r gui/requirements-dev.txt
PYTHONPATH=gui python -m pytest gui/smoke_test.py -q
```

## Endpoints

- `GET /api/health` — service and repo-root status
- `GET /api/meta` — project metadata (`gui/repo.json`)
- `GET /api/tree` — shallow file listing
- `GET /api/docs` — markdown/reST documents
- `GET /api/file?rel=PATH` — text preview, path-traversal protected
- `GET /api/search?q=TERM` — file-name search

## Safety

Read-only by design; no shell execution, no network egress, synthetic/demo data
only. Ports bind to `127.0.0.1`. _Generated with AI assistance (opencode,
2026-12-09); human review required before release._
