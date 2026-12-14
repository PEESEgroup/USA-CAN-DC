from __future__ import annotations

import hashlib

import pytest

from employment import data_pipeline


class _Response:
    status_code = 200
    headers = {"ETag": '"fixed"', "Last-Modified": "Thu, 01 Jan 2026 00:00:00 GMT"}

    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, _size: int):
        yield self.payload


def _manifest(payload: bytes, digest: str) -> dict:
    return {
        "schema_version": 1,
        "raw_directory": "raw",
        "normalized_directory": "normalized",
        "sources": {
            "sample": {
                "url": "https://official.example/sample.csv",
                "filename": "sample.csv",
                "source_data_year": 2024,
                "source_price_year": 2024,
                "sha256": digest,
            }
        },
    }


def test_download_is_atomic_verified_and_reusable_offline(tmp_path, monkeypatch):
    payload = b"official snapshot\n"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(data_pipeline, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        data_pipeline.requests, "get", lambda *args, **kwargs: _Response(payload)
    )

    manifest = _manifest(payload, digest)
    data_pipeline.download_sources(manifest)
    assert (tmp_path / "raw" / "sample.csv").read_bytes() == payload
    assert not (tmp_path / "raw" / "sample.csv.part").exists()
    data_pipeline.download_sources(manifest, offline=True)
    data_pipeline.verify_downloads(manifest)
    assert "BEA_API_KEY" not in (tmp_path / "raw" / "download_lock.json").read_text()


def test_bad_download_hash_is_rejected_without_partial_file(tmp_path, monkeypatch):
    payload = b"changed upstream file\n"
    monkeypatch.setattr(data_pipeline, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        data_pipeline.requests, "get", lambda *args, **kwargs: _Response(payload)
    )
    manifest = _manifest(payload, "0" * 64)

    with pytest.raises(ValueError, match="SHA-256"):
        data_pipeline.download_sources(manifest)
    assert not (tmp_path / "raw" / "sample.csv").exists()
    assert not (tmp_path / "raw" / "sample.csv.part").exists()


def test_offline_missing_cache_fails_explicitly(tmp_path, monkeypatch):
    monkeypatch.setattr(data_pipeline, "REPO_ROOT", tmp_path)
    manifest = _manifest(b"", hashlib.sha256(b"").hexdigest())
    with pytest.raises(FileNotFoundError, match="Offline cache is missing"):
        data_pipeline.download_sources(manifest, offline=True)
