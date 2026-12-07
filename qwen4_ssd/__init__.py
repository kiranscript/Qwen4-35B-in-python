"""Standalone SSD-streamed Qwen4-35B-A3B inference engine package."""

from .config import Qwen4Config
from .engine import Engine, EngineStats
from .loader import (
    DEFAULT_VRAM_RESERVE_BYTES,
    PINNED_Q4_0_GGUF,
    PinnedGGUFManifest,
    VRAMBudget,
    VRAMBudgetError,
    load_config_from_gguf,
    load_gguf,
    parse_gguf_header,
)
from .model import CPUTokenEmbedding, ExpertOffset, PLELayer, PLETable, QuantLinear, Qwen4Model
from .residency import DEFAULT_RAM_RESERVE_BYTES, ResidencyManager
from .state import DeltaNetState, Qwen4State, SparseAttentionState

__all__ = [
    "CPUTokenEmbedding",
    "DEFAULT_RAM_RESERVE_BYTES",
    "DEFAULT_VRAM_RESERVE_BYTES",
    "DeltaNetState",
    "Engine",
    "EngineStats",
    "ExpertOffset",
    "PINNED_Q4_0_GGUF",
    "PLELayer",
    "PLETable",
    "PinnedGGUFManifest",
    "QuantLinear",
    "Qwen4Config",
    "Qwen4Model",
    "Qwen4State",
    "ResidencyManager",
    "SparseAttentionState",
    "VRAMBudget",
    "VRAMBudgetError",
    "load_config_from_gguf",
    "load_gguf",
    "parse_gguf_header",
]
