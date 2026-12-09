"""Header-only zero-mmap GGUF parser and Pinned GGUF loader for Qwen4-35B-A3B."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
from gguf import (
    GGML_QUANT_SIZES,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGMLQuantizationType,
    GGUFValueType,
)

from .config import Qwen4Config
from .io import BlockReader, open_block_reader
from .model import CPUTokenEmbedding, DecoderLayer, ExpertOffset, GatedDeltaNet, QuantLinear, Qwen4Model
from .quant import QuantTensor, QuantType, fold_q5_0_to_q8_0, quant_type_from_ggml
from .residency import DEFAULT_VRAM_RESERVE_BYTES, _resolve_device
from .state import state_vram_bytes

_ROUTED_EXPERT_SUFFIXES = frozenset({"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
_FP32_RESIDENT_SUFFIXES = frozenset(
    {
        "output_hc_norm.weight",
        "hc_attn_norm.weight",
        "hc_ffn_norm.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "indexer.q_norm.weight",
        "indexer.k_norm.weight",
        "ple_norm_key.weight",
        "ple_norm_query.weight",
        "ple_norm_conv.weight",
        "ssm_norm.weight",
        "ssm_a",
        "ssm_dt.bias",
        "ssm_conv1d.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_inp_shexp.weight",
    }
)

_SUPPORTED_GGUF_VERSIONS = frozenset({2, 3})
_DEFAULT_PREFIX_BYTES = 1 << 20
_SHA_CHUNK_BYTES = 8 << 20
_FADVISE_WINDOW_BYTES = 64 << 20


@dataclass(frozen=True)
class PinnedGGUFManifest:
    """Hugging Face revision, byte size, and SHA-256 manifest for a Pinned GGUF."""

    repo_id: str
    filename: str
    revision: str
    size_bytes: int
    sha256: str


PINNED_Q4_0_GGUF = PinnedGGUFManifest(
    repo_id="bartowski/Qwen4-35B-A3B-GGUF",
    filename="Qwen4-35B-A3B-Q4_0.gguf",
    revision="beca70cfdea28322e3ed11e224848936fb0ccfc6",
    size_bytes=32_171_284_768,
    sha256="5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196",
)


def compute_sha256(path: str | Path) -> str:
    """Compute lowercase hex SHA-256 while dropping OS page-cache pages via posix_fadvise."""
    file_path = Path(path)
    digest = hashlib.sha256()
    window_start = 0
    offset = 0
    with file_path.open("rb") as handle:
        fd = handle.fileno()
        while chunk := handle.read(_SHA_CHUNK_BYTES):
            digest.update(chunk)
            offset += len(chunk)
            if offset - window_start >= _FADVISE_WINDOW_BYTES:
                _fadvise_dontneed(fd, window_start, offset - window_start)
                window_start = offset
        _fadvise_dontneed(fd)
    return digest.hexdigest()


_VERIFIED_CACHE_FILENAME = "verified_gguf_hashes.json"
_VERIFIED_CACHE_MAX_ENTRIES = 64


def _verified_cache_path() -> Path:
    root = os.environ.get("QWEN4_SSD_CACHE_DIR") or (Path.home() / ".cache" / "qwen4_ssd")
    return Path(root).expanduser() / _VERIFIED_CACHE_FILENAME


def _stat_key(st: os.stat_result) -> str:
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"


def _read_verified_cache() -> dict[str, str]:
    try:
        raw = json.loads(_verified_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def _record_verified_digest(st: os.stat_result, digest: str) -> None:
    """Remember a digest that was just verified against the file's device, inode, size and mtime."""
    entries = _read_verified_cache()
    key = _stat_key(st)
    entries.pop(key, None)
    entries[key] = digest.lower()
    while len(entries) > _VERIFIED_CACHE_MAX_ENTRIES:
        entries.pop(next(iter(entries)))
    cache_path = _verified_cache_path()
    tmp_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(entries), encoding="utf-8")
        os.replace(tmp_path, cache_path)
    except OSError:
        # A cache that cannot be written only costs a re-hash next time.
        tmp_path.unlink(missing_ok=True)


def _matching_verified_stat_token(
    path: Path,
    *,
    verify: bool,
    expected_digest: str,
    verified_stat_token: tuple[int, int, int, int, str] | None,
) -> bool:
    if not verify or verified_stat_token is None:
        return False
    st = path.stat()
    return verified_stat_token == (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, expected_digest.lower())


def _actual_sha256(
    path: Path,
    *,
    expected_digest: str,
    verified_stat_token: tuple[int, int, int, int, str] | None,
) -> str:
    """Return the file's SHA-256, skipping the hash pass when this exact file was already verified.

    The skip is keyed by device, inode, size and mtime; any change to those re-hashes in full.
    A digest is only ever recorded after a full hash matched what was expected.
    """
    expected = expected_digest.lower()
    if _matching_verified_stat_token(
        path, verify=True, expected_digest=expected, verified_stat_token=verified_stat_token
    ):
        return expected
    st = path.stat()
    if _read_verified_cache().get(_stat_key(st)) == expected:
        return expected
    actual = compute_sha256(path)
    if actual == expected and path.stat() == st:
        _record_verified_digest(st, actual)
    return actual


def resolve_gguf_path(
    source: str | Path | PinnedGGUFManifest | None = None,
    *,
    manifest: PinnedGGUFManifest | None = None,
    expected_sha256: str | None = None,
    revision: str | None = None,
    verify: bool = True,
    cache_dir: str | Path | None = None,
    _verified_stat_token: tuple[int, int, int, int, str] | None = None,
) -> Path:
    """Resolve a local or HF-downloaded GGUF path and strictly enforce size/SHA-256 verification."""
    active_manifest = manifest
    if isinstance(source, PinnedGGUFManifest):
        active_manifest = source if active_manifest is None else active_manifest
        source = None

    if source is None:
        active_manifest = PINNED_Q4_0_GGUF if active_manifest is None else active_manifest
        if revision is not None and revision != active_manifest.revision:
            raise ValueError(
                f"Pinned GGUF revision mismatch for {active_manifest.repo_id}: "
                f"expected {active_manifest.revision!r}, got {revision!r}."
            )
        import huggingface_hub

        downloaded = huggingface_hub.hf_hub_download(
            repo_id=active_manifest.repo_id,
            filename=active_manifest.filename,
            revision=active_manifest.revision,
            cache_dir=cache_dir,
        )
        path = Path(downloaded)
    else:
        path = Path(source)
        if path.is_dir():
            active_manifest = PINNED_Q4_0_GGUF if active_manifest is None else active_manifest
            candidate = path / active_manifest.filename
            if not candidate.is_file():
                raise FileNotFoundError(f"Missing pinned GGUF {active_manifest.filename!r} under {path}.")
            path = candidate
        elif not path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {path}")
        elif active_manifest is None and path.name == PINNED_Q4_0_GGUF.filename:
            active_manifest = PINNED_Q4_0_GGUF

    if active_manifest is not None:
        if not verify:
            raise ValueError("Cannot skip SHA-256 verification for a pinned GGUF manifest.")
        if revision is not None and revision != active_manifest.revision:
            raise ValueError(
                f"Pinned GGUF revision mismatch for {active_manifest.repo_id}: "
                f"expected {active_manifest.revision!r}, got {revision!r}."
            )
        actual_size = path.stat().st_size
        if actual_size != active_manifest.size_bytes:
            raise ValueError(
                f"Pinned GGUF size mismatch for {path.name}: "
                f"expected {active_manifest.size_bytes} bytes, got {actual_size} bytes."
            )
        expected_manifest_sha = active_manifest.sha256.lower()
        actual_sha = _actual_sha256(
            path, expected_digest=expected_manifest_sha, verified_stat_token=_verified_stat_token
        )
        if actual_sha != expected_manifest_sha:
            raise ValueError(
                f"Pinned GGUF SHA-256 mismatch for {path.name}: "
                f"expected {expected_manifest_sha}, got {actual_sha}."
            )
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ValueError(
                f"GGUF SHA-256 mismatch for {path.name}: expected {expected_sha256.lower()}, got {actual_sha}."
            )
        return path

    if revision is not None:
        raise ValueError("revision verification requires a PinnedGGUFManifest.")
    if expected_sha256 is not None:
        if not verify:
            raise ValueError("Cannot skip SHA-256 verification when expected_sha256 is provided.")
        expected_digest = expected_sha256.lower()
        actual_sha = _actual_sha256(path, expected_digest=expected_digest, verified_stat_token=_verified_stat_token)
        if actual_sha != expected_digest:
            raise ValueError(
                f"GGUF SHA-256 mismatch for {path.name}: expected {expected_sha256.lower()}, got {actual_sha}."
            )
        return path
    if verify:
        raise ValueError(
            "Unpinned GGUF path requires expected_sha256, a PinnedGGUFManifest, or explicit verify=False."
        )
    return path

_SCALAR_STRUCT: dict[GGUFValueType, tuple[str, int, Any]] = {
    GGUFValueType.UINT8: ("<B", 1, np.dtype("<u1")),
    GGUFValueType.INT8: ("<b", 1, np.dtype("<i1")),
    GGUFValueType.UINT16: ("<H", 2, np.dtype("<u2")),
    GGUFValueType.INT16: ("<h", 2, np.dtype("<i2")),
    GGUFValueType.UINT32: ("<I", 4, np.dtype("<u4")),
    GGUFValueType.INT32: ("<i", 4, np.dtype("<i4")),
    GGUFValueType.FLOAT32: ("<f", 4, np.dtype("<f4")),
    GGUFValueType.BOOL: ("<?", 1, np.dtype(np.bool_)),
    GGUFValueType.UINT64: ("<Q", 8, np.dtype("<u8")),
    GGUFValueType.INT64: ("<q", 8, np.dtype("<i8")),
    GGUFValueType.FLOAT64: ("<d", 8, np.dtype("<f8")),
}


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def _pread_exact(fd: int, offset: int, length: int, dst: bytearray | None = None) -> bytearray:
    buf = bytearray(length) if dst is None else dst
    view = memoryview(buf)[:length]
    pos = 0
    while pos < length:
        chunk = os.pread(fd, length - pos, offset + pos)
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {length} bytes at offset {offset} (got {pos}).")
        end = pos + len(chunk)
        view[pos:end] = chunk
        pos = end
    return buf


class _PrefixCursor:
    """Incrementally growing header prefix buffer backed by os.pread (zero mmap)."""

    def __init__(self, fd: int, file_size: int, initial_chunk_bytes: int = _DEFAULT_PREFIX_BYTES) -> None:
        if initial_chunk_bytes <= 0:
            raise ValueError(f"initial_chunk_bytes must be positive, got {initial_chunk_bytes}.")
        self._fd = fd
        self._file_size = file_size
        self._chunk = initial_chunk_bytes
        self._buf = bytearray()
        self.pos = 0

    def _ensure(self, need_bytes: int) -> None:
        end = self.pos + need_bytes
        if end <= len(self._buf):
            return
        if end > self._file_size:
            raise ValueError(f"Truncated GGUF header: needed byte {end}, file size is {self._file_size}.")
        target = min(self._file_size, max(end, len(self._buf) * 2, self._chunk))
        grow = target - len(self._buf)
        cur_len = len(self._buf)
        chunk = bytearray(grow)
        _pread_exact(self._fd, cur_len, grow, chunk)
        self._buf.extend(chunk)

    def read_fmt(self, fmt: str, size: int) -> tuple[Any, ...]:
        self._ensure(size)
        vals = struct.unpack_from(fmt, self._buf, self.pos)
        self.pos += size
        return vals

    def read_u32(self) -> int:
        return int(self.read_fmt("<I", 4)[0])

    def read_u64(self) -> int:
        return int(self.read_fmt("<Q", 8)[0])

    def read_str(self) -> str:
        length = self.read_u64()
        self._ensure(length)
        text = bytes(self._buf[self.pos : self.pos + length]).decode("utf-8")
        self.pos += length
        return text

    def read_value(self, vtype: GGUFValueType) -> Any:
        if vtype == GGUFValueType.STRING:
            return self.read_str()
        scalar = _SCALAR_STRUCT.get(vtype)
        if scalar is not None:
            fmt, size, _ = scalar
            return self.read_fmt(fmt, size)[0]
        if vtype == GGUFValueType.ARRAY:
            elem_type = GGUFValueType(self.read_u32())
            count = self.read_u64()
            elem_scalar = _SCALAR_STRUCT.get(elem_type)
            if elem_scalar is not None:
                _, size, np_dtype = elem_scalar
                byte_len = count * size
                self._ensure(byte_len)
                vals = np.frombuffer(self._buf, dtype=np_dtype, count=count, offset=self.pos).tolist()
                self.pos += byte_len
                return vals
            return [self.read_value(elem_type) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype!r}.")


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Parsed GGUF tensor header metadata without mapping or reading tensor payload."""

    name: str
    tensor_type: GGMLQuantizationType
    shape: tuple[int, ...]
    n_elements: int
    n_bytes: int
    data_offset: int

    @property
    def torch_shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.shape))


@dataclass(frozen=True)
class GGUFHeader:
    """In-memory GGUF v2/v3 KV metadata and tensor offset directory."""

    path: Path
    version: int
    alignment: int
    data_offset: int
    kv: dict[str, Any]
    tensors: tuple[GGUFTensorInfo, ...]
    tensor_map: dict[str, GGUFTensorInfo]


def parse_gguf_header(path: str | Path, *, initial_chunk_bytes: int = _DEFAULT_PREFIX_BYTES) -> GGUFHeader:
    """Parse GGUF KV metadata and tensor offsets using prefix buffered pread (zero mmap)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(file_path, flags)
    try:
        file_size = os.fstat(fd).st_size
        cursor = _PrefixCursor(fd, file_size, initial_chunk_bytes=initial_chunk_bytes)
        magic = cursor.read_u32()
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic in {file_path}: 0x{magic:08x}.")
        version = cursor.read_u32()
        if (version & 0xFFFF) == 0:
            raise ValueError(f"Unsupported non-native GGUF byte order in {file_path}.")
        if version not in _SUPPORTED_GGUF_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version} in {file_path}.")

        tensor_count = cursor.read_u64()
        kv_count = cursor.read_u64()

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = cursor.read_str()
            if key in kv:
                raise ValueError(f"Duplicate GGUF metadata key {key!r} in {file_path}.")
            vtype = GGUFValueType(cursor.read_u32())
            kv[key] = cursor.read_value(vtype)

        raw_tensors: list[tuple[str, GGMLQuantizationType, tuple[int, ...], int]] = []
        seen_names: set[str] = set()
        for _ in range(tensor_count):
            name = cursor.read_str()
            if name in seen_names:
                raise ValueError(f"Duplicate GGUF tensor name {name!r} in {file_path}.")
            seen_names.add(name)
            n_dims = cursor.read_u32()
            dims = tuple(cursor.read_u64() for _ in range(n_dims))
            tensor_type = GGMLQuantizationType(cursor.read_u32())
            rel_offset = cursor.read_u64()
            raw_tensors.append((name, tensor_type, dims, rel_offset))

        alignment = int(kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF general.alignment={alignment} in {file_path}.")
        data_offset = ((cursor.pos + alignment - 1) // alignment) * alignment

        tensors: list[GGUFTensorInfo] = []
        tensor_map: dict[str, GGUFTensorInfo] = {}
        for name, tensor_type, dims, rel_offset in raw_tensors:
            n_elements = math.prod(dims) if dims else 1
            block_size, type_size = GGML_QUANT_SIZES[tensor_type]
            if n_elements % block_size != 0:
                raise ValueError(
                    f"Tensor {name!r} has {n_elements} elements, "
                    f"not divisible by {tensor_type.name} block size {block_size}."
                )
            n_bytes = (n_elements * type_size) // block_size
            abs_offset = data_offset + rel_offset
            if abs_offset + n_bytes > file_size:
                raise ValueError(
                    f"Tensor {name!r} range [{abs_offset}, {abs_offset + n_bytes}) exceeds file size {file_size}."
                )
            info = GGUFTensorInfo(
                name=name,
                tensor_type=tensor_type,
                shape=dims,
                n_elements=n_elements,
                n_bytes=n_bytes,
                data_offset=abs_offset,
            )
            tensors.append(info)
            tensor_map[name] = info

        return GGUFHeader(
            path=file_path,
            version=version,
            alignment=alignment,
            data_offset=data_offset,
            kv=kv,
            tensors=tuple(tensors),
            tensor_map=tensor_map,
        )
    finally:
        _fadvise_dontneed(fd)
        os.close(fd)


def _require_kv(header: GGUFHeader, key: str) -> Any:
    if key not in header.kv:
        raise ValueError(f"Missing required GGUF metadata field {key!r}.")
    return header.kv[key]


def _infer_vocab_size(header: GGUFHeader) -> int:
    if "qwen4exp.vocab_size" in header.kv:
        return int(header.kv["qwen4exp.vocab_size"])
    tok_info = header.tensor_map.get("token_embd.weight")
    if tok_info is not None:
        if len(tok_info.shape) != 2:
            raise ValueError(f"Expected 2D token_embd.weight dims, got shape={tok_info.shape}.")
        return int(tok_info.shape[1])
    tokens = header.kv.get("tokenizer.ggml.tokens")
    if isinstance(tokens, Sequence) and not isinstance(tokens, (str, bytes)):
        return len(tokens)
    raise ValueError("Unable to determine vocab_size from GGUF metadata or token_embd.weight.")


def _parse_gguf_config(header: GGUFHeader) -> tuple[Qwen4Config, int]:
    arch = _require_kv(header, "general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"Expected GGUF architecture 'qwen4exp', got {arch!r}.")

    block_count = int(_require_kv(header, "qwen4exp.block_count"))
    n_mtp_layers = int(header.kv.get("qwen4exp.nextn_predict_layers", 0))
    num_hidden_layers = block_count - n_mtp_layers
    if num_hidden_layers <= 0:
        raise ValueError(f"Invalid layer count: block_count={block_count}, nextn_predict_layers={n_mtp_layers}.")

    max_position_embeddings = int(_require_kv(header, "qwen4exp.context_length"))
    hidden_size = int(_require_kv(header, "qwen4exp.embedding_length"))
    num_attention_heads = int(_require_kv(header, "qwen4exp.attention.head_count"))
    num_key_value_heads = int(_require_kv(header, "qwen4exp.attention.head_count_kv"))
    head_dim = int(_require_kv(header, "qwen4exp.attention.key_length"))
    value_length = header.kv.get("qwen4exp.attention.value_length")
    if value_length is not None and int(value_length) != head_dim:
        raise ValueError(f"Mismatched key_length ({head_dim}) and value_length ({int(value_length)}).")
    rms_norm_eps = float(_require_kv(header, "qwen4exp.attention.layer_norm_rms_epsilon"))

    rotary_dim = int(_require_kv(header, "qwen4exp.rope.dimension_count"))
    partial_rotary_factor = rotary_dim / head_dim
    if int(head_dim * partial_rotary_factor) != rotary_dim:
        raise ValueError(f"rotary_dim={rotary_dim} is not exactly representable from head_dim={head_dim}.")
    rope_theta = float(_require_kv(header, "qwen4exp.rope.freq_base"))
    raw_sections = [int(v) for v in _require_kv(header, "qwen4exp.rope.dimension_sections")]
    if len(raw_sections) < 3 or any(v != 0 for v in raw_sections[3:]):
        raise ValueError(f"Unsupported qwen4exp.rope.dimension_sections: {raw_sections!r}.")
    mrope_section = (raw_sections[0], raw_sections[1], raw_sections[2])

    full_attention_interval = int(header.kv.get("qwen4exp.full_attention_interval", 4))
    recurrent_raw = header.kv.get("qwen4exp.attention.recurrent_layers")
    layer_types: list[str] | None = None
    if recurrent_raw is not None:
        if len(recurrent_raw) < num_hidden_layers:
            raise ValueError(
                f"qwen4exp.attention.recurrent_layers length ({len(recurrent_raw)}) "
                f"< num_hidden_layers ({num_hidden_layers})."
            )
        layer_types = [
            "linear_attention" if bool(recurrent_raw[i]) else "indexed_attention"
            for i in range(num_hidden_layers)
        ]

    resolved_layer_types = (
        layer_types
        if layer_types is not None
        else [
            "linear_attention" if (i + 1) % full_attention_interval else "indexed_attention"
            for i in range(num_hidden_layers)
        ]
    )

    linear_conv_kernel_dim = int(_require_kv(header, "qwen4exp.ssm.conv_kernel"))
    linear_key_head_dim = int(_require_kv(header, "qwen4exp.ssm.state_size"))
    linear_num_key_heads = int(_require_kv(header, "qwen4exp.ssm.group_count"))
    linear_num_value_heads = int(_require_kv(header, "qwen4exp.ssm.time_step_rank"))
    ssm_inner_size = int(
        header.kv.get("qwen4exp.ssm.inner_size", linear_num_value_heads * linear_key_head_dim)
    )
    if ssm_inner_size <= 0 or ssm_inner_size % linear_num_value_heads != 0:
        raise ValueError(
            f"qwen4exp.ssm.inner_size ({ssm_inner_size}) must be divisible by "
            f"time_step_rank ({linear_num_value_heads})."
        )
    linear_value_head_dim = ssm_inner_size // linear_num_value_heads

    hc_count = int(_require_kv(header, "qwen4exp.hyper_connection.count"))
    hc_lowrank = int(_require_kv(header, "qwen4exp.hyper_connection.low_rank"))

    indexer_n_heads = int(_require_kv(header, "qwen4exp.attention.indexer.head_count"))
    indexer_head_dim = int(_require_kv(header, "qwen4exp.attention.indexer.key_length"))
    indexer_budget = int(_require_kv(header, "qwen4exp.attention.indexer.top_k"))
    compress_ratios_raw = header.kv.get("qwen4exp.attention.compress_ratios")
    if compress_ratios_raw is not None:
        if len(compress_ratios_raw) < num_hidden_layers:
            raise ValueError(
                f"qwen4exp.attention.compress_ratios length ({len(compress_ratios_raw)}) "
                f"< num_hidden_layers ({num_hidden_layers})."
            )
        qsa_ratios = {
            int(compress_ratios_raw[i])
            for i, lt in enumerate(resolved_layer_types)
            if lt == "indexed_attention"
        }
        if qsa_ratios:
            if len(qsa_ratios) != 1:
                raise ValueError(f"Expected uniform QSA compress_ratio, got {sorted(qsa_ratios)}.")
            indexer_compress_ratio = next(iter(qsa_ratios))
        else:
            positive = [int(v) for v in compress_ratios_raw if int(v) > 0]
            indexer_compress_ratio = positive[0] if positive else 4
    else:
        indexer_compress_ratio = 4

    num_experts = int(_require_kv(header, "qwen4exp.expert_count"))
    num_experts_per_tok = int(_require_kv(header, "qwen4exp.expert_used_count"))
    moe_intermediate_size = int(_require_kv(header, "qwen4exp.expert_feed_forward_length"))
    shared_expert_intermediate_size = int(_require_kv(header, "qwen4exp.expert_shared_feed_forward_length"))
    vocab_size = _infer_vocab_size(header)

    raw_ple_layers = header.kv.get("qwen4exp.ple.layers")
    raw_image_token_id = header.kv.get("qwen4exp.ple.image_token_id")
    image_token_id = None if raw_image_token_id is None else int(raw_image_token_id)

    eos_token_id: int | None
    if raw_ple_layers is not None and len(raw_ple_layers) > 0:
        ple_layer_ids = tuple(int(idx) + 1 for idx in raw_ple_layers)
        ngram_size = int(_require_kv(header, "qwen4exp.ple.ngram_size"))
        heads_per_ngram = int(_require_kv(header, "qwen4exp.ple.heads_per_ngram"))
        ple_conv_kernel_size = int(_require_kv(header, "qwen4exp.ple.conv_kernel"))
        eos_token_id = int(_require_kv(header, "qwen4exp.ple.eos_token_id"))
        ple_head_dim = int(_require_kv(header, "qwen4exp.embedding_length_per_layer_input"))
        ple_embed_dim = ple_head_dim * (ngram_size - 1) * heads_per_ngram
        raw_mult = header.kv.get("qwen4exp.ple.layer_multipliers")
        raw_offsets = header.kv.get("qwen4exp.ple.head_offsets")
        raw_vocabs = header.kv.get("qwen4exp.ple.head_vocab_sizes")
        ple_layer_multipliers = None if raw_mult is None else tuple(int(v) for v in raw_mult)
        ple_head_offsets = None if raw_offsets is None else tuple(int(v) for v in raw_offsets)
        ple_head_vocab_sizes = None if raw_vocabs is None else tuple(int(v) for v in raw_vocabs)
    else:
        ple_layer_ids = ()
        ngram_size = 3
        heads_per_ngram = 8
        ple_conv_kernel_size = 4
        raw_eos = header.kv.get("qwen4exp.ple.eos_token_id")
        eos_token_id = None if raw_eos is None else int(raw_eos)
        ple_embed_dim = None
        ple_layer_multipliers = None
        ple_head_offsets = None
        ple_head_vocab_sizes = None

    config = Qwen4Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        full_attention_interval=full_attention_interval,
        layer_types=layer_types,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
        max_position_embeddings=max_position_embeddings,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=1,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        output_gate_type="sigmoid",
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        norm_topk_prob=True,
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=ple_conv_kernel_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        eos_token_id=eos_token_id,
        image_token_id=image_token_id,
        ple_layer_multipliers=ple_layer_multipliers,
        ple_head_vocab_sizes=ple_head_vocab_sizes,
        ple_head_offsets=ple_head_offsets,
    )
    return config, block_count


def load_config_from_gguf(source: str | Path | GGUFHeader) -> Qwen4Config:
    """Build a ``Qwen4Config`` from zero-mmap GGUF header metadata."""
    header = source if isinstance(source, GGUFHeader) else parse_gguf_header(source)
    config, _ = _parse_gguf_config(header)
    return config


@dataclass(frozen=True)
class VRAMBudget:
    """Itemized GPU VRAM requirement before allocating weights or KV caches."""

    backbone_bytes: int
    q5_fold_delta_bytes: int
    recurrent_state_bytes: int
    kv_cache_bytes: int
    reserve_bytes: int
    max_seq_len: int
    kv_dtype: torch.dtype

    @property
    def total_bytes(self) -> int:
        return (
            self.backbone_bytes
            + self.q5_fold_delta_bytes
            + self.recurrent_state_bytes
            + self.kv_cache_bytes
            + self.reserve_bytes
        )

    def format_error(self, available_bytes: int) -> str:
        def _mib(n: int) -> str:
            return f"{n / (1024 * 1024):9.2f} MiB"

        shortfall = self.total_bytes - available_bytes
        rows = [
            f"VRAM budget exceeded for max_seq_len={self.max_seq_len} (kv_dtype={self.kv_dtype}):",
            f"  {'Item':<26} {'Bytes':>15} {'MiB':>13}",
            "  " + "-" * 56,
            f"  {'backbone_bytes':<26} {self.backbone_bytes:>15,d} {_mib(self.backbone_bytes)}",
            f"  {'q5_fold_delta_bytes':<26} {self.q5_fold_delta_bytes:>15,d} {_mib(self.q5_fold_delta_bytes)}",
            f"  {'recurrent_state_bytes':<26} {self.recurrent_state_bytes:>15,d} {_mib(self.recurrent_state_bytes)}",
            f"  {'kv_cache_bytes':<26} {self.kv_cache_bytes:>15,d} {_mib(self.kv_cache_bytes)}",
            f"  {'reserve_bytes':<26} {self.reserve_bytes:>15,d} {_mib(self.reserve_bytes)}",
            "  " + "-" * 56,
            f"  {'total_required_bytes':<26} {self.total_bytes:>15,d} {_mib(self.total_bytes)}",
            f"  {'available_vram_bytes':<26} {available_bytes:>15,d} {_mib(available_bytes)}",
            f"  {'shortfall_bytes':<26} {shortfall:>15,d} {_mib(shortfall)}",
        ]
        return "\n".join(rows)


class VRAMBudgetError(MemoryError):
    """Raised when itemized VRAM requirements exceed available GPU memory."""

    def __init__(self, message: str, *, budget: VRAMBudget, available_bytes: int) -> None:
        super().__init__(message)
        self.budget = budget
        self.available_bytes = available_bytes


def _is_fp32_resident(name: str) -> bool:
    if name in _FP32_RESIDENT_SUFFIXES:
        return True
    if name.startswith("blk."):
        _, _, suffix = name[4:].partition(".")
        return suffix in _FP32_RESIDENT_SUFFIXES
    return False


def resolve_max_seq_len(config: Qwen4Config, max_seq_len: int | None) -> int:
    return min(config.max_position_embeddings, 8192) if max_seq_len is None else max_seq_len


def estimate_vram_budget(
    header: GGUFHeader,
    config: Qwen4Config,
    *,
    dtype: torch.dtype,
    kv_dtype: torch.dtype | None = None,
    max_seq_len: int | None = None,
    reserve_bytes: int = DEFAULT_VRAM_RESERVE_BYTES,
) -> VRAMBudget:
    """Compute itemized VRAM requirement directly from GGUF header metadata."""
    if reserve_bytes < 0:
        raise ValueError(f"reserve_bytes must be non-negative, got {reserve_bytes}.")
    resolved_seq_len = resolve_max_seq_len(config, max_seq_len)
    resolved_kv_dtype = dtype if kv_dtype is None else kv_dtype

    backbone_bytes = 0
    q5_fold_delta_bytes = 0
    for info in header.tensors:
        if info.name in ("token_embd.weight", "per_layer_token_embd.weight"):
            continue
        if info.name.startswith("blk."):
            layer_str, sep, suffix = info.name[4:].partition(".")
            if sep and layer_str.isdigit():
                layer_idx = int(layer_str)
                if layer_idx >= config.num_hidden_layers:
                    continue
                if suffix in _ROUTED_EXPERT_SUFFIXES:
                    continue
        if info.tensor_type == GGMLQuantizationType.Q5_0:
            backbone_bytes += info.n_bytes
            folded_bytes = (info.n_elements // 32) * 34
            q5_fold_delta_bytes += folded_bytes - info.n_bytes
        elif info.tensor_type in (
            GGMLQuantizationType.Q4_0,
            GGMLQuantizationType.Q4_1,
            GGMLQuantizationType.Q8_0,
            GGMLQuantizationType.Q6_K,
        ):
            backbone_bytes += info.n_bytes
        elif info.tensor_type == GGMLQuantizationType.F32 and _is_fp32_resident(info.name):
            backbone_bytes += info.n_elements * 4
        else:
            backbone_bytes += info.n_elements * dtype.itemsize

    recurrent_state_bytes, kv_cache_bytes = state_vram_bytes(
        config, resolved_seq_len, dtype=dtype, kv_dtype=resolved_kv_dtype
    )
    return VRAMBudget(
        backbone_bytes=backbone_bytes,
        q5_fold_delta_bytes=q5_fold_delta_bytes,
        recurrent_state_bytes=recurrent_state_bytes,
        kv_cache_bytes=kv_cache_bytes,
        reserve_bytes=reserve_bytes,
        max_seq_len=resolved_seq_len,
        kv_dtype=resolved_kv_dtype,
    )


def check_vram_budget(
    budget: VRAMBudget,
    *,
    device: torch.device,
    vram_budget_bytes: int | None = None,
    already_allocated_backbone: bool = False,
) -> None:
    """Fail fast with an itemized ``VRAMBudgetError`` if required VRAM exceeds available memory."""
    if vram_budget_bytes is not None:
        if vram_budget_bytes < 0:
            raise ValueError(f"vram_budget_bytes must be non-negative, got {vram_budget_bytes}.")
        available = vram_budget_bytes
    elif device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        available = free_bytes + (
            budget.backbone_bytes + budget.q5_fold_delta_bytes if already_allocated_backbone else 0
        )
    else:
        return

    if budget.total_bytes > available:
        raise VRAMBudgetError(budget.format_error(available), budget=budget, available_bytes=available)


_GLOBAL_TENSOR_MAP = {
    "output_hc_norm.weight": "hyper_connection_mixer.hc_norm.weight",
    "output_hc_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
    "output_hc_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight",
    "output.weight": "lm_head.weight",
}

_LAYER_HC_DIRECT_MAP = {
    "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
}

_LAYER_HC_SPLIT_MAP = {
    "hc_attn_down_inject.weight": (
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.block_inject_weight.weight",
    ),
    "hc_ffn_down_inject.weight": (
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
    ),
}

_LAYER_MOE_MAP = {
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}

_LAYER_QSA_MAP = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "indexer.q_proj.weight": "self_attn.indexer.q_proj.weight",
    "indexer.k_proj.weight": "self_attn.indexer.k_proj.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
}

_LAYER_PLE_DIRECT_MAP = {
    "ple_key.weight": "ple.key_proj.weight",
    "ple_value.weight": "ple.value_proj.weight",
    "ple_norm_key.weight": "ple.norm_key.weight",
    "ple_norm_query.weight": "ple.norm_query.weight",
    "ple_norm_conv.weight": "ple.norm_conv.weight",
}

_QUANT_GGML_TYPES = frozenset(
    {
        GGMLQuantizationType.Q4_0,
        GGMLQuantizationType.Q4_1,
        GGMLQuantizationType.Q5_0,
        GGMLQuantizationType.Q8_0,
        GGMLQuantizationType.Q6_K,
    }
)


def _read_tensor_payload(
    fd: int, info: GGUFTensorInfo, *, dtype: torch.dtype
) -> QuantTensor | tuple[torch.Tensor, torch.dtype]:
    buf = bytearray(info.n_bytes)
    _pread_exact(fd, info.data_offset, info.n_bytes, buf)
    shape = info.torch_shape

    if info.tensor_type in _QUANT_GGML_TYPES:
        if len(shape) != 2:
            raise ValueError(f"Expected 2D quantized tensor for {info.name!r}, got shape={shape}.")
        raw_u8 = np.frombuffer(buf, dtype=np.uint8)
        if info.tensor_type == GGMLQuantizationType.Q5_0:
            folded = fold_q5_0_to_q8_0(raw_u8.reshape(shape[0], -1))
            return QuantTensor.from_raw(folded, QuantType.Q8_0, shape[0], shape[1])
        return QuantTensor.from_raw(raw_u8, quant_type_from_ggml(int(info.tensor_type)), shape[0], shape[1])

    if info.tensor_type == GGMLQuantizationType.BF16:
        arr = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return torch.from_numpy(arr).view(torch.bfloat16), dtype
    if info.tensor_type == GGMLQuantizationType.F32:
        arr_f32 = np.frombuffer(buf, dtype=np.float32).reshape(shape)
        target_dt = torch.float32 if _is_fp32_resident(info.name) else dtype
        return torch.from_numpy(arr_f32), target_dt
    if info.tensor_type == GGMLQuantizationType.F16:
        arr_f16 = np.frombuffer(buf, dtype=np.float16).reshape(shape)
        return torch.from_numpy(arr_f16), dtype
    raise ValueError(f"Unsupported GGUF tensor dtype {info.tensor_type.name} for {info.name!r}.")


def _slice_rows(value: QuantTensor | torch.Tensor, start: int, end: int) -> QuantTensor | torch.Tensor:
    if isinstance(value, QuantTensor):
        return QuantTensor(value.data[start:end].contiguous(), value.quant_type, end - start, value.in_features)
    return value[start:end]


def _cat_rows(parts: Sequence[QuantTensor | torch.Tensor]) -> QuantTensor | torch.Tensor:
    if isinstance(parts[0], QuantTensor):
        qparts = [p for p in parts if isinstance(p, QuantTensor)]
        return QuantTensor(
            torch.cat([p.data for p in qparts], dim=0).contiguous(),
            qparts[0].quant_type,
            sum(p.out_features for p in qparts),
            qparts[0].in_features,
        )
    tparts = [p for p in parts if isinstance(p, torch.Tensor)]
    return torch.cat(tparts, dim=0)


def _unreorder_v_heads(
    value: QuantTensor | torch.Tensor,
    *,
    num_k_heads: int,
    v_per_k: int,
    head_dim: int,
) -> QuantTensor | torch.Tensor:
    if isinstance(value, QuantTensor):
        raw = value.data
        reshaped = raw.reshape(v_per_k, num_k_heads, head_dim, raw.shape[1])
        reordered = reshaped.transpose(0, 1).contiguous().reshape(raw.shape)
        return QuantTensor(reordered, value.quant_type, value.out_features, value.in_features)
    shape = list(value.shape)
    reshaped_t = value.reshape(v_per_k, num_k_heads, head_dim, *shape[1:])
    return reshaped_t.transpose(0, 1).contiguous().reshape(*shape)


def _assign_weight(
    modules: dict[str, nn.Module],
    param_name: str,
    payload: QuantTensor | torch.Tensor,
    *,
    device: torch.device,
    target_dtype: torch.dtype,
    expected_shapes: dict[str, tuple[int, ...]],
    loaded_params: set[str],
    use_triton: bool,
) -> None:
    expected_shape = expected_shapes.get(param_name)
    if expected_shape is None:
        raise ValueError(f"Unexpected target model parameter {param_name!r}.")
    if param_name in loaded_params:
        raise ValueError(f"Duplicate assignment for parameter {param_name!r}.")
    if tuple(payload.shape) != expected_shape:
        raise ValueError(f"Shape mismatch for {param_name!r}: expected {expected_shape}, got {tuple(payload.shape)}.")

    mod_path, _, attr_name = param_name.rpartition(".")
    if isinstance(payload, QuantTensor):
        if attr_name != "weight":
            raise ValueError(f"Quantized payload only supported on '.weight' modules, got {param_name!r}.")
        parent_path, _, child_name = mod_path.rpartition(".")
        parent_mod = modules[parent_path]
        setattr(parent_mod, child_name, QuantLinear(payload.to(device=device), use_triton=use_triton))
    else:
        module = modules[mod_path]
        materialized = payload.to(device=device, dtype=target_dtype, copy=True).contiguous()
        module.register_parameter(attr_name, nn.Parameter(materialized, requires_grad=False))
    loaded_params.add(param_name)


def _load_deltanet_tensor(
    suffix: str,
    payload: QuantTensor | torch.Tensor,
    *,
    layer_idx: int,
    config: Qwen4Config,
    modules: dict[str, nn.Module],
    device: torch.device,
    target_dtype: torch.dtype,
    expected_shapes: dict[str, tuple[int, ...]],
    loaded_params: set[str],
    use_triton: bool,
) -> None:
    prefix = f"layers.{layer_idx}.linear_attn"
    num_k = config.linear_num_key_heads
    v_per_k = config.linear_v_per_k
    head_v = config.linear_value_head_dim
    key_dim = config.linear_key_dim
    val_dim = config.linear_value_dim
    conv_dim = config.linear_conv_dim

    def assign(name: str, val: QuantTensor | torch.Tensor) -> None:
        _assign_weight(
            modules,
            f"{prefix}.{name}",
            val,
            device=device,
            target_dtype=target_dtype,
            expected_shapes=expected_shapes,
            loaded_params=loaded_params,
            use_triton=use_triton,
        )

    if suffix == "attn_qkv_gate.weight":
        qk = _slice_rows(payload, 0, 2 * key_dim)
        v = _unreorder_v_heads(
            _slice_rows(payload, 2 * key_dim, conv_dim), num_k_heads=num_k, v_per_k=v_per_k, head_dim=head_v
        )
        z = _unreorder_v_heads(
            _slice_rows(payload, conv_dim, conv_dim + val_dim), num_k_heads=num_k, v_per_k=v_per_k, head_dim=head_v
        )
        assign("in_proj_qkv.weight", _cat_rows((qk, v)))
        assign("in_proj_z.weight", z)
        return

    if suffix == "ssm_beta_alpha.weight":
        n_v = config.linear_num_value_heads
        b_un = _unreorder_v_heads(_slice_rows(payload, 0, n_v), num_k_heads=num_k, v_per_k=v_per_k, head_dim=1)
        a_un = _unreorder_v_heads(_slice_rows(payload, n_v, 2 * n_v), num_k_heads=num_k, v_per_k=v_per_k, head_dim=1)
        assign("in_proj_b.weight", b_un)
        assign("in_proj_a.weight", a_un)
        return

    if suffix == "ssm_conv1d.weight":
        assert isinstance(payload, torch.Tensor)
        qk_conv, v_conv = torch.split(payload, [2 * key_dim, val_dim], dim=0)
        v_conv_un = _unreorder_v_heads(v_conv, num_k_heads=num_k, v_per_k=v_per_k, head_dim=head_v)
        assert isinstance(v_conv_un, torch.Tensor)
        conv_un = torch.cat([qk_conv, v_conv_un], dim=0)
        if conv_un.ndim == 2:
            conv_un = conv_un.unsqueeze(1)
        assign("conv1d.weight", conv_un)
        return

    if suffix == "ssm_a":
        assign("ssm_a", _unreorder_v_heads(payload, num_k_heads=num_k, v_per_k=v_per_k, head_dim=1))
        return
    if suffix == "ssm_dt.bias":
        assign("dt_bias", _unreorder_v_heads(payload, num_k_heads=num_k, v_per_k=v_per_k, head_dim=1))
        return
    if suffix == "ssm_norm.weight":
        assign("norm.weight", payload)
        return
    if suffix == "ssm_out.weight":
        assign("out_proj.weight", payload)
        deltanet = cast(GatedDeltaNet, modules[prefix])
        deltanet.ssm_out_gguf_v_order = True
        deltanet.use_triton = use_triton
        return
    raise ValueError(f"Unsupported DeltaNet GGUF tensor blk.{layer_idx}.{suffix!r}.")


EXPERT_PAGE_BYTES = 4096


def _build_layer_expert_offsets(
    layer_idx: int,
    config: Qwen4Config,
    layer_exps: dict[str, GGUFTensorInfo],
) -> tuple[list[ExpertOffset], int]:
    """Return the layer's per-expert file offsets and its head offset (file offset modulo 4 KiB).

    Zero-copy O_DIRECT reads need every Routed expert matrix to be a whole number of 4 KiB pages, so that
    every expert in the layer (and its gate, up and down matrices) starts at the same offset within a page.
    """
    expected_keys = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
    missing = [k for k in expected_keys if k not in layer_exps]
    if missing:
        raise ValueError(f"Layer {layer_idx} missing routed expert tensor(s): {missing}.")

    gate_info = layer_exps["ffn_gate_exps.weight"]
    up_info = layer_exps["ffn_up_exps.weight"]
    down_info = layer_exps["ffn_down_exps.weight"]

    exp_gate_shape = (config.num_experts, config.moe_intermediate_size, config.hidden_size)
    exp_down_shape = (config.num_experts, config.hidden_size, config.moe_intermediate_size)
    if gate_info.torch_shape != exp_gate_shape or up_info.torch_shape != exp_gate_shape:
        raise ValueError(
            f"Layer {layer_idx} routed gate/up shape mismatch: {gate_info.torch_shape}, {up_info.torch_shape}."
        )
    if down_info.torch_shape != exp_down_shape:
        raise ValueError(f"Layer {layer_idx} routed down shape mismatch: {down_info.torch_shape}.")

    gate_qt = quant_type_from_ggml(int(gate_info.tensor_type))
    up_qt = quant_type_from_ggml(int(up_info.tensor_type))
    down_qt = quant_type_from_ggml(int(down_info.tensor_type))
    if gate_qt != QuantType.Q4_0 or up_qt != QuantType.Q4_0:
        raise ValueError(f"Layer {layer_idx} routed gate/up must be Q4_0, got {gate_qt.name}/{up_qt.name}.")
    if down_qt not in (QuantType.Q4_0, QuantType.Q4_1):
        raise ValueError(f"Layer {layer_idx} routed down must be Q4_0 or Q4_1, got {down_qt.name}.")

    gate_bytes = gate_info.n_bytes // config.num_experts
    up_bytes = up_info.n_bytes // config.num_experts
    down_bytes = down_info.n_bytes // config.num_experts
    for matrix, info, per_expert in (
        ("gate", gate_info, gate_bytes),
        ("up", up_info, up_bytes),
        ("down", down_info, down_bytes),
    ):
        if per_expert * config.num_experts != info.n_bytes or per_expert % EXPERT_PAGE_BYTES:
            raise ValueError(
                f"Layer {layer_idx} routed {matrix} matrices are {info.n_bytes / config.num_experts:g} bytes per "
                f"expert, not a whole number of {EXPERT_PAGE_BYTES}-byte pages. Zero-copy reads need every "
                f"routed expert matrix to be whole pages so that all experts in a layer share one head offset."
            )
    heads = [info.data_offset % EXPERT_PAGE_BYTES for info in (gate_info, up_info, down_info)]
    head_offset = heads[0]
    if len(set(heads)) != 1:
        raise ValueError(
            f"Layer {layer_idx} routed gate/up/down matrices do not share one head offset within a "
            f"{EXPERT_PAGE_BYTES}-byte page: {heads[0]}, {heads[1]}, {heads[2]}."
        )
    offsets = [
        ExpertOffset(
            gate_offset=gate_info.data_offset + e * gate_bytes,
            gate_bytes=gate_bytes,
            up_offset=up_info.data_offset + e * up_bytes,
            up_bytes=up_bytes,
            down_offset=down_info.data_offset + e * down_bytes,
            down_bytes=down_bytes,
            down_quant_type=down_qt,
            gate_quant_type=gate_qt,
            up_quant_type=up_qt,
        )
        for e in range(config.num_experts)
    ]
    return offsets, head_offset


_LAYER_DIRECT_MAP = {
    **_LAYER_HC_DIRECT_MAP,
    **_LAYER_MOE_MAP,
}


def load_gguf(
    source: str | Path | PinnedGGUFManifest | None = None,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    kv_dtype: torch.dtype | None = None,
    max_seq_len: int | None = None,
    vram_budget_bytes: int | None = None,
    reserve_bytes: int = DEFAULT_VRAM_RESERVE_BYTES,
    use_io_uring: bool = True,
    use_triton: bool = True,
    residency: bool = True,
    manifest: PinnedGGUFManifest | None = None,
    expected_sha256: str | None = None,
    revision: str | None = None,
    verify: bool = True,
    cache_dir: str | Path | None = None,
    _verified_stat_token: tuple[int, int, int, int, str] | None = None,
) -> Qwen4Model:
    """Load an unmodified quantized ``qwen4exp`` GGUF directly with zero mmap and O_DIRECT streaming."""
    if dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ValueError(f"Unsupported target weight dtype: {dtype}.")

    target_device = _resolve_device(device)
    path = resolve_gguf_path(
        source,
        manifest=manifest,
        expected_sha256=expected_sha256,
        revision=revision,
        verify=verify,
        cache_dir=cache_dir,
        _verified_stat_token=_verified_stat_token,
    )
    header = parse_gguf_header(path)
    config, block_count = _parse_gguf_config(header)
    budget = estimate_vram_budget(
        header, config, dtype=dtype, kv_dtype=kv_dtype, max_seq_len=max_seq_len, reserve_bytes=reserve_bytes
    )
    check_vram_budget(budget, device=target_device, vram_budget_bytes=vram_budget_bytes)

    with torch.device("meta"):
        model = Qwen4Model(config)
    model._from_gguf = True
    model._default_residency = bool(residency)
    model.vram_backbone_bytes = budget.backbone_bytes
    model.vram_q5_fold_delta_bytes = budget.q5_fold_delta_bytes

    modules = dict(model.named_modules())
    expected_shapes = {
        name: tuple(param.shape)
        for name, param in model.named_parameters()
        if not name.endswith((".mlp.experts.gate_proj", ".mlp.experts.up_proj", ".mlp.experts.down_proj"))
    }
    loaded_params: set[str] = set()
    routed_expert_infos: dict[int, dict[str, GGUFTensorInfo]] = {idx: {} for idx in range(config.num_hidden_layers)}

    def assign(param_name: str, val: QuantTensor | torch.Tensor, target_dt: torch.dtype) -> None:
        _assign_weight(
            modules,
            param_name,
            val,
            device=target_device,
            target_dtype=target_dt,
            expected_shapes=expected_shapes,
            loaded_params=loaded_params,
            use_triton=use_triton,
        )

    reader: BlockReader = open_block_reader(path, use_io_uring=use_io_uring)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        model.attach_block_reader(reader)
        for info in header.tensors:
            if info.name == "per_layer_token_embd.weight":
                if not config.has_ple or len(config.ple_layer_indices) != 1:
                    raise ValueError(
                        "Found per_layer_token_embd.weight in GGUF, but config does not configure a single PLE layer."
                    )
                if len(info.torch_shape) != 2:
                    raise ValueError(f"Expected 2D per_layer_token_embd.weight, got shape={info.torch_shape}.")
                ple_idx = config.ple_layer_indices[0]
                model.ple_tables[ple_idx].set_block_reader(
                    reader,
                    data_offset=info.data_offset,
                    num_rows=info.torch_shape[0],
                    tensor_type=int(info.tensor_type),
                    stats_callback=model._record_nvme_read,
                )
                continue

            if info.name == "token_embd.weight":
                tok_res = _read_tensor_payload(fd, info, dtype=dtype)
                tok_weight: QuantTensor | torch.Tensor = (
                    tok_res if isinstance(tok_res, QuantTensor) else tok_res[0].clone()
                )
                if tuple(tok_weight.shape) != expected_shapes["embed_tokens.weight"]:
                    raise ValueError(
                        f"Shape mismatch for 'embed_tokens.weight': "
                        f"expected {expected_shapes['embed_tokens.weight']}, got {tuple(tok_weight.shape)}."
                    )
                model.embed_tokens = CPUTokenEmbedding(tok_weight, out_device=target_device, out_dtype=dtype)
                loaded_params.add("embed_tokens.weight")
                continue

            if info.name in _GLOBAL_TENSOR_MAP:
                loaded = _read_tensor_payload(fd, info, dtype=dtype)
                payload, target_dt = (loaded, dtype) if isinstance(loaded, QuantTensor) else loaded
                assign(_GLOBAL_TENSOR_MAP[info.name], payload, target_dt)
                continue

            if not info.name.startswith("blk."):
                raise ValueError(f"Unsupported GGUF tensor name: {info.name!r}.")

            layer_str, sep, suffix = info.name[4:].partition(".")
            if not sep or not layer_str.isdigit():
                raise ValueError(f"Malformed GGUF block tensor name: {info.name!r}.")
            layer_idx = int(layer_str)
            if config.num_hidden_layers <= layer_idx < block_count:
                continue
            if layer_idx >= block_count:
                raise ValueError(f"GGUF tensor {info.name!r} has layer_idx={layer_idx} >= block_count={block_count}.")
            if suffix in _ROUTED_EXPERT_SUFFIXES:
                routed_expert_infos[layer_idx][suffix] = info
                continue

            loaded = _read_tensor_payload(fd, info, dtype=dtype)
            payload, target_dt = (loaded, dtype) if isinstance(loaded, QuantTensor) else loaded
            lp = f"layers.{layer_idx}"

            if suffix in _LAYER_DIRECT_MAP:
                if suffix == "ffn_gate_inp_shexp.weight" and isinstance(payload, torch.Tensor) and payload.ndim == 1:
                    payload = payload.unsqueeze(0)
                assign(f"{lp}.{_LAYER_DIRECT_MAP[suffix]}", payload, target_dt)
            elif suffix in _LAYER_HC_SPLIT_MAP:
                down_name, inject_name = _LAYER_HC_SPLIT_MAP[suffix]
                assign(f"{lp}.{down_name}", _slice_rows(payload, 0, config.hc_lowrank), target_dt)
                assign(
                    f"{lp}.{inject_name}",
                    _slice_rows(payload, config.hc_lowrank, config.hc_lowrank + config.hc_count),
                    target_dt,
                )
            elif config.is_ple_layer(layer_idx) and suffix in _LAYER_PLE_DIRECT_MAP:
                assign(f"{lp}.{_LAYER_PLE_DIRECT_MAP[suffix]}", payload, target_dt)
            elif config.is_ple_layer(layer_idx) and suffix == "ple_conv1d.weight":
                assert isinstance(payload, torch.Tensor)
                assign(f"{lp}.ple.conv1d.weight", payload.unsqueeze(1) if payload.ndim == 2 else payload, target_dt)
            elif config.is_linear_layer(layer_idx):
                _load_deltanet_tensor(
                    suffix,
                    payload,
                    layer_idx=layer_idx,
                    config=config,
                    modules=modules,
                    device=target_device,
                    target_dtype=target_dt,
                    expected_shapes=expected_shapes,
                    loaded_params=loaded_params,
                    use_triton=use_triton,
                )
            elif suffix in _LAYER_QSA_MAP:
                assign(f"{lp}.{_LAYER_QSA_MAP[suffix]}", payload, target_dt)
            else:
                raise ValueError(f"Unsupported GGUF tensor {info.name!r}.")

        missing_params = sorted(set(expected_shapes) - loaded_params)
        if missing_params:
            raise ValueError(
                f"Incomplete GGUF checkpoint: missing {len(missing_params)} parameter(s), "
                f"first few: {missing_params[:5]}."
            )

        expert_scratch: dict[tuple[str, int, bool], torch.Tensor] = {}
        for layer_idx in range(config.num_hidden_layers):
            offsets, head_offset = _build_layer_expert_offsets(layer_idx, config, routed_expert_infos[layer_idx])
            model.expert_head_offsets[layer_idx] = head_offset
            for exp_id, loc in enumerate(offsets):
                model.expert_offsets[(layer_idx, exp_id)] = loc
            cast(DecoderLayer, model.layers[layer_idx]).mlp.experts.set_streaming(
                reader,
                offsets,
                use_triton=use_triton,
                scratch=expert_scratch,
                stats_callback=model._record_nvme_read,
            )

        for layer_idx in config.ple_layer_indices:
            if not model.ple_tables[layer_idx].is_configured:
                raise ValueError(
                    f"PLE layer {layer_idx} is configured, but per_layer_token_embd.weight was not found in GGUF."
                )

        model.rotary_emb.to(device=target_device)
        meta_leftovers = [name for name, p in model.named_parameters() if p.is_meta]
        if meta_leftovers:
            raise RuntimeError(f"Unmaterialized meta parameters after load: {meta_leftovers[:5]}.")
        return model.eval()
    except BaseException:
        reader.close()
        raise
    finally:
        _fadvise_dontneed(fd)
        os.close(fd)
