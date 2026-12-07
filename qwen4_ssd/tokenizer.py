"""GGUF-native ``tiktoken`` tokenizer and ChatML/sampling helpers for ``qwen4-ssd``."""

from __future__ import annotations

import codecs
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import tiktoken
from gguf import TokenType

if TYPE_CHECKING:
    import torch

from .loader import PINNED_Q4_0_GGUF, GGUFHeader, parse_gguf_header

QWEN4_VOCAB_SIZE = 248_320
QWEN4_BASE_VOCAB_SIZE = 248_044
QWEN4_ENDOFTEXT_TOKEN_ID = 248_044
QWEN4_IM_START_TOKEN_ID = 248_045
QWEN4_IM_END_TOKEN_ID = 248_046
QWEN4_THINK_START_TOKEN_ID = 248_068
QWEN4_THINK_END_TOKEN_ID = 248_069
QWEN4_STOP_TOKEN_IDS = frozenset({QWEN4_IM_END_TOKEN_ID, QWEN4_ENDOFTEXT_TOKEN_ID})

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

QWEN4_CONTROL_TOKENS: dict[int, str] = {
    248_044: "<|endoftext|>",
    248_045: "<|im_start|>",
    248_046: "<|im_end|>",
    248_047: "<|object_ref_start|>",
    248_048: "<|object_ref_end|>",
    248_049: "<|box_start|>",
    248_050: "<|box_end|>",
    248_051: "<|quad_start|>",
    248_052: "<|quad_end|>",
    248_053: "<|vision_start|>",
    248_054: "<|vision_end|>",
    248_055: "<|vision_pad|>",
    248_056: "<|image_pad|>",
    248_057: "<|video_pad|>",
    248_058: "<tool_call>",
    248_059: "</tool_call>",
    248_060: "<|fim_prefix|>",
    248_061: "<|fim_middle|>",
    248_062: "<|fim_suffix|>",
    248_063: "<|fim_pad|>",
    248_064: "<|repo_name|>",
    248_065: "<|file_sep|>",
    248_066: "<tool_response>",
    248_067: "</tool_response>",
    248_068: "<think>",
    248_069: "</think>",
    248_070: "<|audio_start|>",
    248_071: "<|audio_end|>",
    248_072: "<tts_pad>",
    248_073: "<tts_text_bos>",
    248_074: "<tts_text_eod>",
    248_075: "<tts_text_bos_single>",
    248_076: "<|audio_pad|>",
}

VISIBLE_SPECIAL_TOKENS = frozenset(
    {
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    }
)

_KNOWN_CONTROL_STRINGS = frozenset(QWEN4_CONTROL_TOKENS.values())
_RESERVED_PAD_RE = re.compile(r"^\[PAD\d+\]$")
_ANGLE_CONTROL_RE = re.compile(r"^<\|[^|\s]+\|>$")
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@lru_cache(maxsize=1)
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return GPT-2's invertible byte-to-Unicode-character mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


@lru_cache(maxsize=1)
def _gpt2_unicode_to_bytes_table() -> dict[str, int]:
    return {ch: byte for byte, ch in gpt2_bytes_to_unicode().items()}


def gpt2_unicode_to_bytes(token: str) -> bytes:
    """Decode a GPT-2 Unicode-encoded BPE token string back to raw bytes."""
    table = _gpt2_unicode_to_bytes_table()
    try:
        return bytes(table[ch] for ch in token)
    except KeyError as exc:
        raise ValueError(f"Non-GPT2 byte character {exc.args[0]!r} in token {token!r}.") from exc


def bytes_to_gpt2_unicode(raw: bytes) -> str:
    """Encode raw bytes into GPT-2's reversible Unicode BPE representation."""
    table = gpt2_bytes_to_unicode()
    return "".join(table[b] for b in raw)


@dataclass(frozen=True)
class EncodeSegment:
    """One chat-template segment specifying whether control tokens may be matched."""

    text: str
    allow_special: bool


class Qwen4Tokenizer:
    """GGUF-backed native ``tiktoken`` tokenizer with anti-injection segmented encoding."""

    def __init__(
        self,
        encoding: tiktoken.Encoding,
        *,
        special_tokens: dict[str, int] | None = None,
        stop_token_ids: frozenset[int] = QWEN4_STOP_TOKEN_IDS,
        suppressed_token_ids: frozenset[int] = frozenset(),
        eos_token_id: int | None = None,
        vocab_size: int | None = None,
        rank_to_id: dict[int, int] | None = None,
        id_to_rank: dict[int, int] | None = None,
    ) -> None:
        self.encoding = encoding
        self.special_tokens = dict(special_tokens) if special_tokens is not None else {}
        self.stop_token_ids = stop_token_ids
        self.suppressed_token_ids = suppressed_token_ids
        self.eos_token_id = eos_token_id
        self.vocab_size = encoding.n_vocab if vocab_size is None else vocab_size
        self._rank_to_id = rank_to_id
        self._id_to_rank = id_to_rank

    def encode_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode one segment, disabling special-token matching for untrusted text."""
        if not text:
            return []
        if allow_special:
            raw_ids = self.encoding.encode(text, allowed_special="all")
        else:
            raw_ids = self.encoding.encode(text, allowed_special=set(), disallowed_special=())
        if self._rank_to_id is not None:
            return [self._rank_to_id[tid] for tid in raw_ids]
        return raw_ids

    def encode_segments(self, segments: Sequence[EncodeSegment]) -> list[int]:
        """Encode a sequence of ``EncodeSegment`` items into token IDs."""
        token_ids: list[int] = []
        for seg in segments:
            token_ids.extend(self.encode_segment(seg.text, allow_special=seg.allow_special))
        return token_ids

    def build_turn_segments(
        self,
        user_message: str,
        *,
        turn_index: int = 0,
        system: str | None = None,
        thinking: bool = True,
        close_previous: bool = True,
    ) -> list[EncodeSegment]:
        """Build anti-injection ChatML segments for turn 0 or an incremental follow-up turn."""
        if turn_index < 0:
            raise ValueError(f"turn_index must be >= 0, got {turn_index}.")
        segments: list[EncodeSegment] = []
        if turn_index == 0:
            effort = "high" if thinking else "off"
            segments.extend(
                [
                    EncodeSegment("<|im_start|>system\n", allow_special=True),
                    EncodeSegment(f"Reasoning effort is set to {effort}.", allow_special=False),
                    EncodeSegment("<|im_end|>\n", allow_special=True),
                ]
            )
            if system is not None:
                segments.extend(
                    [
                        EncodeSegment("<|im_start|>system\n", allow_special=True),
                        EncodeSegment(system, allow_special=False),
                        EncodeSegment("<|im_end|>\n", allow_special=True),
                    ]
                )
            user_prefix = "<|im_start|>user\n"
        else:
            user_prefix = "<|im_end|>\n<|im_start|>user\n" if close_previous else "<|im_start|>user\n"

        assistant_tail = "<|im_end|>\n<|im_start|>assistant\n<think>"
        if not thinking:
            assistant_tail += "</think>"
        segments.extend(
            [
                EncodeSegment(user_prefix, allow_special=True),
                EncodeSegment(user_message, allow_special=False),
                EncodeSegment(assistant_tail, allow_special=True),
            ]
        )
        return segments

    def build_chat_segments(
        self,
        prompt: str,
        *,
        system: str | None = None,
        thinking: bool = True,
    ) -> list[EncodeSegment]:
        """Build segmented Qwen4 single-turn ChatML segments."""
        return self.build_turn_segments(prompt, turn_index=0, system=system, thinking=thinking)

    def encode_chat_turn(
        self,
        user_message: str,
        *,
        turn_index: int = 0,
        system: str | None = None,
        thinking: bool = True,
        close_previous: bool = True,
    ) -> list[int]:
        """Encode one user turn (turn 0 with system headers, or incremental turn > 0)."""
        return self.encode_segments(
            self.build_turn_segments(
                user_message,
                turn_index=turn_index,
                system=system,
                thinking=thinking,
                close_previous=close_previous,
            )
        )

    def encode_chat_prompt(
        self,
        prompt: str,
        *,
        system: str | None = None,
        thinking: bool = True,
        use_chat_template: bool = True,
    ) -> list[int]:
        """Encode a single prompt with or without Qwen4's anti-injection ChatML template."""
        if not use_chat_template:
            return self.encode_segment(prompt, allow_special=False)
        return self.encode_segments(self.build_chat_segments(prompt, system=system, thinking=thinking))

    def decode_token_bytes(self, token_id: int) -> bytes:
        """Return raw UTF-8 bytes for a single base or special token ID."""
        internal_id = self._id_to_rank[token_id] if self._id_to_rank is not None else token_id
        return self.encoding.decode_single_token_bytes(internal_id)

    def is_stop_token(self, token_id: int) -> bool:
        """Return whether ``token_id`` terminates generation."""
        return token_id in self.stop_token_ids

    def is_suppressed_token(self, token_id: int) -> bool:
        """Return whether ``token_id`` should be omitted from user-visible decoded text."""
        return token_id in self.suppressed_token_ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode a token sequence cleanly using an incremental UTF-8 decoder."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        chunks: list[str] = []
        for token_id in token_ids:
            if skip_special_tokens and self.is_suppressed_token(token_id):
                continue
            piece = decoder.decode(self.decode_token_bytes(token_id), final=False)
            if piece:
                chunks.append(piece)
        tail = decoder.decode(b"", final=True)
        if tail:
            chunks.append(tail)
        return "".join(chunks)


def _resolve_gguf_tokenizer_source(source: str | Path) -> Path:
    path = Path(source)
    if path.is_dir():
        candidate = path / PINNED_Q4_0_GGUF.filename
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing pinned GGUF {PINNED_Q4_0_GGUF.filename!r} under {path}.")
        return candidate
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    return path


def _decode_gguf_token_bytes(tok_str: str, ttype: int | None) -> bytes:
    if ttype == int(TokenType.BYTE):
        m = _BYTE_TOKEN_RE.match(tok_str)
        if m is not None:
            return bytes([int(m.group(1), 16)])
    return gpt2_unicode_to_bytes(tok_str)


def _merges_require_reordering(
    merges: Sequence[str],
    str_to_id: dict[str, int],
) -> bool:
    prev_id = -1
    for entry in merges:
        parts = entry.split(" ")
        if len(parts) != 2:
            continue
        merged_id = str_to_id.get(parts[0] + parts[1])
        if merged_id is None:
            continue
        if merged_id <= prev_id:
            return True
        prev_id = merged_id
    return False


def _reorder_merges_ranks(
    merges: Sequence[str],
    mergeable_ranks: dict[bytes, int],
    special_tokens: dict[str, int],
    str_to_id: dict[str, int],
) -> tuple[dict[bytes, int], dict[str, int], dict[int, int], dict[int, int]]:
    ordered_ids: list[int] = []
    seen_ids: set[int] = set()

    for raw_bytes, gid in sorted(mergeable_ranks.items(), key=lambda kv: kv[1]):
        if len(raw_bytes) == 1:
            ordered_ids.append(gid)
            seen_ids.add(gid)

    for entry in merges:
        parts = entry.split(" ")
        if len(parts) != 2:
            continue
        merged_gid = str_to_id.get(parts[0] + parts[1])
        if merged_gid is not None and merged_gid not in seen_ids:
            ordered_ids.append(merged_gid)
            seen_ids.add(merged_gid)

    for _, gid in sorted(mergeable_ranks.items(), key=lambda kv: kv[1]):
        if gid not in seen_ids:
            ordered_ids.append(gid)
            seen_ids.add(gid)

    id_to_bytes = {gid: raw for raw, gid in mergeable_ranks.items()}
    ranked_mergeable: dict[bytes, int] = {}
    rank_to_id: dict[int, int] = {}
    id_to_rank: dict[int, int] = {}
    for rank, gid in enumerate(ordered_ids):
        ranked_mergeable[id_to_bytes[gid]] = rank
        rank_to_id[rank] = gid
        id_to_rank[gid] = rank

    ranked_special: dict[str, int] = {}
    next_rank = len(ordered_ids)
    for name, gid in sorted(special_tokens.items(), key=lambda kv: kv[1]):
        ranked_special[name] = next_rank
        rank_to_id[next_rank] = gid
        id_to_rank[gid] = next_rank
        next_rank += 1
    return ranked_mergeable, ranked_special, rank_to_id, id_to_rank


def load_tokenizer_from_gguf(source: str | Path | GGUFHeader) -> Qwen4Tokenizer:
    """Reconstruct Qwen4's native ``tiktoken`` tokenizer from GGUF metadata with zero mmap."""
    header = source if isinstance(source, GGUFHeader) else parse_gguf_header(_resolve_gguf_tokenizer_source(source))
    raw_tokens = header.kv.get("tokenizer.ggml.tokens")
    if not isinstance(raw_tokens, Sequence) or isinstance(raw_tokens, (str, bytes)) or len(raw_tokens) == 0:
        raise ValueError("Missing or empty required GGUF metadata field 'tokenizer.ggml.tokens'.")
    tokens = [str(tok) for tok in raw_tokens]

    raw_types = header.kv.get("tokenizer.ggml.token_type")
    token_types: list[int] | None = None
    if raw_types is not None:
        if isinstance(raw_types, (str, bytes)) or not isinstance(raw_types, Sequence):
            raise ValueError("GGUF metadata 'tokenizer.ggml.token_type' must be a sequence of ints.")
        token_types = [int(t) for t in raw_types]
        if len(token_types) != len(tokens):
            raise ValueError(
                f"Mismatched tokenizer.ggml.tokens ({len(tokens)}) and token_type ({len(token_types)})."
            )

    raw_eos = header.kv.get("tokenizer.ggml.eos_token_id")
    eos_token_id = int(raw_eos) if raw_eos is not None else None

    mergeable_ranks: dict[bytes, int] = {}
    special_tokens: dict[str, int] = {}
    base_str_to_id: dict[str, int] = {}

    if token_types is not None:
        for idx, (tok_str, ttype) in enumerate(zip(tokens, token_types, strict=True)):
            if ttype == int(TokenType.UNUSED):
                special_tokens[f"<|reserved_token_{idx}|>"] = idx
            elif ttype in (int(TokenType.CONTROL), int(TokenType.USER_DEFINED), int(TokenType.UNKNOWN)):
                key = tok_str if tok_str and tok_str not in special_tokens else f"<|reserved_token_{idx}|>"
                special_tokens[key] = idx
            else:
                raw_bytes = _decode_gguf_token_bytes(tok_str, ttype)
                mergeable_ranks[raw_bytes] = idx
                base_str_to_id[tok_str] = idx
    elif len(tokens) == QWEN4_VOCAB_SIZE:
        for idx in range(QWEN4_BASE_VOCAB_SIZE):
            tok_str = tokens[idx]
            mergeable_ranks[gpt2_unicode_to_bytes(tok_str)] = idx
            base_str_to_id[tok_str] = idx
        for idx in range(QWEN4_BASE_VOCAB_SIZE, QWEN4_VOCAB_SIZE):
            tok_str = tokens[idx]
            name = f"<|reserved_token_{idx}|>" if _RESERVED_PAD_RE.match(tok_str) else tok_str
            special_tokens[name] = idx
    else:
        for idx, tok_str in enumerate(tokens):
            if _RESERVED_PAD_RE.match(tok_str):
                special_tokens[f"<|reserved_token_{idx}|>"] = idx
            elif tok_str in _KNOWN_CONTROL_STRINGS or _ANGLE_CONTROL_RE.match(tok_str):
                special_tokens[tok_str] = idx
            else:
                mergeable_ranks[gpt2_unicode_to_bytes(tok_str)] = idx
                base_str_to_id[tok_str] = idx

    raw_merges = header.kv.get("tokenizer.ggml.merges")
    rank_to_id: dict[int, int] | None = None
    id_to_rank: dict[int, int] | None = None
    enc_mergeable = mergeable_ranks
    enc_special = special_tokens
    if isinstance(raw_merges, Sequence) and not isinstance(raw_merges, (str, bytes)):
        merges = [str(m) for m in raw_merges]
        if _merges_require_reordering(merges, base_str_to_id):
            enc_mergeable, enc_special, rank_to_id, id_to_rank = _reorder_merges_ranks(
                merges, mergeable_ranks, special_tokens, base_str_to_id
            )

    encoding = tiktoken.Encoding(
        name="qwen4",
        pat_str=PAT_STR,
        mergeable_ranks=enc_mergeable,
        special_tokens=enc_special,
    )
    stop_ids: set[int] = set()
    for stop_name in ("<|im_end|>", "<|endoftext|>"):
        if stop_name in special_tokens:
            stop_ids.add(special_tokens[stop_name])
    if eos_token_id is not None:
        stop_ids.add(eos_token_id)
    if not stop_ids:
        stop_ids.update(QWEN4_STOP_TOKEN_IDS)

    suppressed_ids = frozenset(
        idx for name, idx in special_tokens.items() if name not in VISIBLE_SPECIAL_TOKENS
    )
    return Qwen4Tokenizer(
        encoding,
        special_tokens=special_tokens,
        stop_token_ids=frozenset(stop_ids),
        suppressed_token_ids=suppressed_ids,
        eos_token_id=eos_token_id,
        vocab_size=len(tokens),
        rank_to_id=rank_to_id,
        id_to_rank=id_to_rank,
    )


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
    *,
    seed: int | None = None,
) -> int:
    """Sample a next token ID via greedy argmax or temperature + top-k + top-p nucleus filtering."""
    import torch

    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError(f"logits must be a non-empty 1D tensor, got shape={tuple(logits.shape)}.")
    if math.isnan(temperature) or math.isinf(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}.")
    if math.isnan(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}.")
    if generator is not None and seed is not None:
        raise ValueError("Pass either generator or seed, not both.")

    if temperature == 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    target_device = generator.device if generator is not None else logits.device
    active_gen = (
        torch.Generator(device=target_device).manual_seed(seed)
        if (generator is None and seed is not None)
        else generator
    )
    scaled = logits.detach().to(device=target_device, dtype=torch.float32) / temperature

    if 0 < top_k < scaled.numel():
        cand_logits, cand_indices = torch.topk(scaled, top_k, dim=-1)
    elif top_p < 1.0:
        cand_logits, cand_indices = torch.sort(scaled, descending=True)
    else:
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=active_gen).item())

    cand_probs = torch.softmax(cand_logits, dim=-1)
    if top_p < 1.0:
        cum_probs = torch.cumsum(cand_probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        cand_probs = cand_probs.masked_fill(remove, 0.0)
        cand_probs = cand_probs / cand_probs.sum(dim=-1, keepdim=True)

    pos = int(torch.multinomial(cand_probs, num_samples=1, generator=active_gen).item())
    return int(cand_indices[pos].item())
