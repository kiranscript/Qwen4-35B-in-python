"""Seam: the loader's GGUF verification skips re-hashing a file it already verified (#16)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

import qwen4_ssd.loader as loader_mod


@pytest.fixture
def hash_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(tmp_path / "cache"))
    calls: list[Path] = []
    real = loader_mod.compute_sha256

    def counting(path: str | Path) -> str:
        calls.append(Path(path))
        return real(path)

    monkeypatch.setattr(loader_mod, "compute_sha256", counting)
    return calls


def _make_file(tmp_path: Path, payload: bytes = b"tiny gguf stand-in" * 100) -> tuple[Path, str]:
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def test_first_load_hashes_and_later_loads_do_not(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)

    assert loader_mod.resolve_gguf_path(path, expected_sha256=digest) == path
    assert len(hash_calls) == 1

    assert loader_mod.resolve_gguf_path(path, expected_sha256=digest) == path
    assert loader_mod.resolve_gguf_path(path, expected_sha256=digest) == path
    assert len(hash_calls) == 1


def test_changed_mtime_forces_a_rehash(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)
    loader_mod.resolve_gguf_path(path, expected_sha256=digest)
    assert len(hash_calls) == 1

    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

    assert loader_mod.resolve_gguf_path(path, expected_sha256=digest) == path
    assert len(hash_calls) == 2


def test_changed_size_forces_a_rehash_and_a_corrupted_file_is_refused(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)
    loader_mod.resolve_gguf_path(path, expected_sha256=digest)
    st = path.stat()

    with path.open("ab") as handle:
        handle.write(b"x")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # restore mtime: only the size differs

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(path, expected_sha256=digest)
    assert len(hash_calls) == 2


def test_wrong_hash_is_refused_even_after_the_file_was_verified(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)
    loader_mod.resolve_gguf_path(path, expected_sha256=digest)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(path, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(path, expected_sha256="0" * 64)


def test_wrong_hash_is_refused_on_first_sight_and_never_cached(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(path, expected_sha256="0" * 64)
    assert len(hash_calls) == 1

    # The right hash must still be checked for real, not served from a poisoned cache.
    assert loader_mod.resolve_gguf_path(path, expected_sha256=digest) == path
    assert len(hash_calls) == 2


def test_pinned_manifest_path_uses_the_same_cache(tmp_path: Path, hash_calls: list[Path]) -> None:
    path, digest = _make_file(tmp_path)
    manifest = loader_mod.PinnedGGUFManifest(
        repo_id="test/repo", filename=path.name, revision="r1", size_bytes=path.stat().st_size, sha256=digest
    )

    assert loader_mod.resolve_gguf_path(path, manifest=manifest) == path
    assert loader_mod.resolve_gguf_path(path, manifest=manifest) == path
    assert len(hash_calls) == 1

    bad = loader_mod.PinnedGGUFManifest(
        repo_id="test/repo", filename=path.name, revision="r1", size_bytes=path.stat().st_size, sha256="1" * 64
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(path, manifest=bad)
