"""Smoke tests for the read-only repository console."""
import importlib
import os
from pathlib import Path

from fastapi.testclient import TestClient

os.environ.setdefault("REPO_ROOT", str(Path(__file__).resolve().parent.parent))
app_module = importlib.import_module("backend.app")
client = TestClient(app_module.app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["repo_root_present"] is True


def test_meta_has_name():
    response = client.get("/api/meta")
    assert response.status_code == 200
    assert response.json()["name"]


def test_tree_and_docs():
    assert client.get("/api/tree").status_code == 200
    assert client.get("/api/docs").status_code == 200


def test_readme_readable():
    response = client.get("/api/file", params={"rel": "README.md"})
    if Path(os.environ["REPO_ROOT"]).joinpath("README.md").is_file():
        assert response.status_code == 200
        assert "content" in response.json()


def test_path_traversal_blocked():
    response = client.get("/api/file", params={"rel": "../../etc/passwd"})
    assert response.status_code in (403, 404)
