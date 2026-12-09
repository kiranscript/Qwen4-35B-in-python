"""Parity-gated benchmark harness and local CUDA llama.cpp verification for ``qwen4-ssd``."""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import hmac
import json
import math
import os
import platform
import re
import resource
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from bench.power import ac_power_online
from qwen4_ssd.loader import PINNED_Q4_0_GGUF, resolve_gguf_path
from qwen4_ssd.residency import cgroup_memory_max_bytes


def _with_reference(load: Any, use_triton: bool, *args: Any, **kwargs: Any) -> Any:
    """Load a model, swapping in the eager PyTorch reference from the tests unless Triton can run it.

    The package only ships Triton kernels. The oracle lives in ``tests/eager_reference.py`` (ADR-0008), so the PyTorch
    reference modes (and CPU runs of the synthetic-GGUF tests) need a repo checkout.
    """
    model = load(*args, **kwargs)
    if use_triton and str(kwargs.get("device", "cpu")).split(":")[0] == "cuda":
        return model
    try:
        from tests.eager_reference import eager
    except ImportError as exc:  # pragma: no cover - only outside a repo checkout
        raise RuntimeError("The eager PyTorch reference lives in tests/; run from a repo checkout.") from exc
    return eager(model)


def _decode_eagerly(model: Any) -> None:
    """Make engines on ``model`` decode through the eager path instead of replaying CUDA graphs (tests/ only)."""
    try:
        from tests.eager_reference import install_decode_oracle
    except ImportError as exc:  # pragma: no cover - only outside a repo checkout
        raise RuntimeError("Eager decoding lives in tests/; run from a repo checkout.") from exc
    install_decode_oracle()
    model._eager_reference = True


if TYPE_CHECKING:
    from qwen4_ssd.engine import Engine, EngineStats
    from qwen4_ssd.state import Qwen4State

DEFAULT_LLAMA_CPP_DIR = Path("~/opt/llama.cpp")
MEMORY_ENVELOPE_VRAM_BYTES = 4 * 1024**3
MEMORY_ENVELOPE_RAM_BYTES = 6 * 1024**3
TIER2_MIN_COSINE_SIMILARITY = 0.995
TIER2_TIE_MARGIN = 0.05
# Frozen near-tie router disagreement bounds before held-out verification (see ADR-0006):
# On the initial 60 tokens (7,200 layer-tokens), 891 disagreements occurred with max prob_gap = 0.001940
# and max logit_gap = 0.201713. Tighter than uniform 1/256 (= 0.003906); catches shifted/broken routers.
TIER2_ROUTER_MAX_PROB_GAP = 0.0025
TIER2_ROUTER_MAX_LOGIT_GAP = 0.25
TIER3_MAX_ABS_DIFF = 1e-2
TOPK_TRACE_MAGIC = 0x5134544B

# Verified Qwen4-35B-A3B token IDs from the Pinned GGUF tokenizer.ggml.tokens.
# Includes <|endoftext|> (248044, PLE n-gram reset token) and <|im_start|>/<|im_end|>.
TIER2_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "factual_english",
        "tokens": [
            760, 6511, 314, 9338, 369, 11751, 13, 198, 9419, 11,
            1814, 0, 12654, 369, 264, 4778, 11, 4145, 11, 4101,
        ],
    },
    {
        "name": "python_code",
        "tokens": [
            727, 15336, 7, 77, 1590, 198, 460, 307, 413, 307,
            2564, 220, 16, 745, 15336, 7, 77, 471, 220, 16,
        ],
    },
    {
        "name": "ple_eos_reset",
        "tokens": [
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248044,
            248045, 74455, 198, 760, 6511, 314, 9338, 369, 11751, 13,
        ],
    },
)

# Held-out 3 x 20 tokens tokenized from the Pinned GGUF (math, non-English, ChatML dialogue)
# added strictly after freezing TIER2_ROUTER_MAX_PROB_GAP and TIER2_ROUTER_MAX_LOGIT_GAP.
TIER2_HELDOUT_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "heldout_math",
        "tokens": [
            50, 3815, 2923, 539, 2923, 25, 1423, 660, 1865, 830,
            1332, 830, 61, 18, 471, 220, 21, 87, 61, 17,
        ],
    },
    {
        "name": "heldout_non_english",
        "tokens": [
            8482, 61203, 9966, 2295, 209452, 501, 197745, 909, 2455, 2346,
            1146, 21183, 8045, 26, 220, 115197, 15303, 246922, 14876, 96715,
        ],
    },
    {
        "name": "heldout_dialogue",
        "tokens": [
            248045, 846, 198, 6503, 1167, 16451, 19, 1542, 383, 264,
            220, 19, 5213, 21966, 30, 248046, 198, 248045, 74455, 198,
        ],
    },
)


# Fixed 2056-token real-text Tier 3 prompt tokenized blindly from
# GLOSSARY.md + docs/adr/0001..0005 before running Tier 3 experiments.
TIER3_REALTEXT_TOKENS: tuple[int, ...] = (
    2, 1167, 16451, 19, 12, 18, 20, 33, 3309, 69486, 271, 32, 16866, 11,
    32680, 12654, 321, 81280, 263, 42903, 4560, 364, 4162, 279, 1510, 48, 16451, 19,
    12, 18, 20, 33, 6481, 18, 33, 63, 1414, 1558, 24660, 4613, 264, 220,
    19, 14944, 33, 18588, 1354, 321, 220, 21, 14944, 33, 21360, 7786, 539, 16350,
    69764, 11312, 5774, 494, 23683, 7575, 35160, 13, 271, 550, 11106, 271, 13962, 4744,
    33763, 271, 332, 6196, 28336, 92217, 198, 63, 48, 16451, 19, 12, 18, 20,
    33, 6481, 18, 33, 7561, 279, 12924, 1558, 28336, 411, 4560, 5004, 25, 1141,
    220, 19, 15, 45759, 24197, 1414, 23776, 5346, 1141, 2972, 9235, 1898, 159034, 11116,
    10806, 22927, 369, 680, 314, 6676, 13, 198, 1511, 972, 22487, 1167, 16451, 19,
    318, 354, 35134, 681, 629, 10673, 11, 76342, 55665, 1558, 271, 332, 19661, 6738,
    6000, 92217, 198, 3833, 314, 279, 220, 18, 15, 13094, 12, 51319, 13224, 303,
    279, 2972, 6196, 28336, 93868, 20368, 264, 8097, 6948, 2972, 674, 3127, 1528, 332,
    791, 3817, 4598, 1056, 22494, 888, 3162, 10885, 13, 198, 1511, 972, 22487, 326,
    9221, 6000, 11, 13094, 6000, 11, 61911, 6000, 271, 332, 95088, 12, 51319, 6000,
    92217, 198, 3833, 314, 279, 220, 16, 15, 1167, 16451, 69355, 59930, 318, 48,
    7532, 8, 13224, 303, 279, 2972, 6196, 28336, 332, 318, 28068, 11400, 6000, 681,
    25460, 685, 310, 1510, 1209, 261, 66536, 63, 318, 17, 11, 15, 19, 23,
    8, 3162, 10885, 494, 1141, 2972, 79852, 6297, 332, 4417, 264, 9218, 84209, 13,
    198, 1511, 972, 22487, 2400, 12, 51319, 6000, 11, 3521, 6000, 11, 6326, 6000,
    318, 354, 35134, 8, 271, 332, 674, 3127, 1528, 92217, 198, 760, 8097, 6948,
    791, 25546, 4779, 321, 2716, 53843, 4011, 11354, 3808, 10885, 539, 1754, 2972, 19661,
    6738, 6000, 159034, 11116, 1331, 1503, 524, 2965, 440, 2193, 2984, 13, 198, 1511,
    972, 22487, 326, 9221, 1528, 11, 7920, 1528, 11, 6297, 271, 332, 79852, 6297,
    92217, 198, 760, 9476, 6679, 321, 2663, 318, 6915, 84209, 6679, 8, 8341, 3808,
    3162, 10885, 539, 1754, 2972, 95088, 12, 51319, 6000, 159034, 8020, 2972, 95088, 12,
    51319, 13224, 332, 599, 799, 13, 198, 1511, 972, 22487, 6297, 318, 354, 35134,
    681, 1528, 271, 332, 71432, 12, 7496, 92217, 198, 760, 2943, 37441, 31088, 16456,
    27718, 36794, 3079, 25, 220, 19, 7561, 1510, 36794, 23023, 12748, 25, 220, 17,
    20, 21, 31789, 421, 60322, 14835, 31088, 22327, 2094, 1754, 1146, 45759, 303, 279,
    2972, 6196, 28336, 159034, 198, 1511, 972, 22487, 31088, 3511, 318, 354, 35134, 681,
    10390, 3511, 271, 332, 24797, 36, 2424, 92217, 198, 760, 5227, 43314, 2424, 2945,
    303, 1396, 6000, 314, 279, 2972, 6196, 28336, 93868, 28109, 1754, 3817, 1472, 220,
    23, 314, 220, 17, 20, 21, 2972, 49, 17978, 11312, 332, 5346, 220, 16,
    5904, 6009, 13, 198, 1511, 972, 22487, 91613, 11, 28964, 45, 318, 354, 35134,
    681, 11312, 271, 332, 49, 17978, 6009, 92217, 198, 3833, 314, 279, 220, 17,
    20, 21, 33539, 5227, 43314, 22983, 2491, 27718, 23825, 7561, 1510, 446, 7561, 1510,
    2829, 31789, 4613, 264, 6000, 579, 2972, 24797, 36, 2424, 93868, 9476, 383, 23683,
    7575, 4613, 279, 2972, 47, 19936, 54802, 19913, 332, 321, 27984, 1083, 10281, 2972,
    1026, 24954, 61038, 332, 383, 7244, 13, 198, 1511, 972, 22487, 6009, 4528, 11,
    50319, 11, 52853, 271, 332, 9235, 1898, 92217, 198, 760, 3495, 7869, 1099, 443,
    12, 1466, 35838, 6751, 18054, 1898, 29752, 17, 15, 13, 20, 33, 4868, 11,
    8977, 506, 6000, 220, 17, 8, 75237, 947, 1506, 943, 383, 1754, 3817, 318,
    16, 21, 6761, 791, 3817, 364, 2330, 91431, 321, 479, 80239, 8, 321, 2483,
    364, 1414, 2972, 4132, 477, 332, 440, 279, 2972, 6196, 28336, 159034, 198, 1511,
    972, 22487, 644, 1466, 11, 37794, 1898, 318, 354, 35134, 1892, 421, 18675, 310,
    279, 3817, 37794, 681, 307, 12, 1466, 13914, 271, 332, 44, 4100, 1901, 92217,
    198, 760, 16923, 85958, 59780, 6000, 27718, 33831, 13, 19, 15, 31789, 49718, 4613,
    279, 2972, 47, 19936, 54802, 19913, 332, 364, 63520, 45543, 13, 72938, 3162, 343,
    16, 13, 198, 1511, 972, 22487, 9665, 1558, 11, 1727, 77, 6000, 271, 13962,
    14269, 594, 1737, 24954, 271, 332, 47, 19936, 54802, 19913, 92217, 198, 760, 3074,
    632, 26288, 1510, 39240, 27366, 43765, 16451, 19, 12, 18, 20, 33, 6481, 18,
    33, 11668, 38, 19913, 63, 27718, 48, 16451, 19, 12, 18, 20, 33, 6481, 18,
    33, 27325, 19, 62, 15, 75021, 1644, 31789, 4528, 999, 10503, 539, 1141, 462,
    34098, 18036, 22841, 321, 21050, 12, 17, 20, 21, 13, 11396, 411, 4560, 321,
    279, 2972, 62428, 332, 1301, 411, 4581, 999, 5774, 440, 6942, 12977, 1996, 8714,
    13, 198, 1511, 972, 22487, 279, 13914, 11, 279, 54802, 19913, 318, 354, 35134,
    681, 1996, 10866, 12524, 271, 332, 10327, 33256, 92217, 198, 760, 2503, 10042, 7786,
    411, 4560, 369, 5617, 321, 23185, 2272, 25, 1510, 169629, 220, 19, 14944, 33,
    63, 21966, 18588, 1354, 321, 1510, 169629, 220, 21, 14944, 33, 63, 3357, 21360,
    383, 13928, 14, 7198, 43, 17, 13, 198, 1511, 972, 22487, 11436, 3798, 11,
    20012, 31184, 271, 332, 1026, 24954, 25165, 92217, 198, 3833, 314, 279, 2250, 5638,
    5684, 9668, 2972, 49, 17978, 11312, 332, 303, 41662, 4478, 321, 34217, 8390, 25,
    279, 21966, 2972, 18232, 1354, 5883, 93868, 279, 3357, 2972, 32784, 25165, 93868, 321,
    279, 2972, 47, 19936, 54802, 19913, 332, 383, 23683, 7575, 35160, 13, 198, 1511,
    972, 22487, 6297, 2119, 11, 974, 1043, 6000, 271, 332, 18232, 1354, 5883, 92217,
    198, 760, 8097, 6948, 7087, 314, 21966, 15250, 9668, 3882, 2972, 49, 17978, 11312,
    332, 15784, 279, 29754, 18394, 2397, 17830, 517, 53566, 11, 2972, 674, 3127, 1528,
    93868, 321, 2972, 79852, 6297, 159034, 198, 1511, 972, 22487, 21966, 6297, 11, 6009,
    4779, 271, 332, 32784, 25165, 92217, 198, 760, 59056, 46120, 3357, 61932, 7087, 9668,
    7948, 2972, 49, 17978, 11312, 332, 3514, 12404, 494, 279, 2972, 18232, 1354, 5883,
    332, 2785, 279, 2972, 10327, 33256, 159034, 198, 1511, 972, 22487, 13540, 6297, 11,
    3357, 974, 1043, 271, 332, 71764, 9167, 92217, 198, 32, 8097, 6948, 23014, 4613,
    279, 2972, 18232, 1354, 5883, 332, 466, 2972, 32784, 25165, 332, 26678, 799, 4434,
    47029, 10027, 11, 6009, 816, 44646, 2972, 49, 17978, 6009, 332, 95296, 13, 198,
    1511, 972, 22487, 6297, 4202, 11, 4011, 9167, 11, 4528, 2424, 271, 332, 608,
    3982, 4011, 92217, 198, 32, 11886, 8097, 6948, 21966, 26622, 1429, 310, 1542, 8981,
    799, 12105, 2972, 49, 17978, 11312, 332, 318, 28049, 3514, 823, 286, 3882, 2972,
    71764, 15250, 332, 494, 279, 2972, 18232, 1354, 5883, 40557, 321, 310, 5091, 1923,
    30319, 290, 25903, 2261, 2972, 1073, 66538, 829, 7320, 159034, 198, 1511, 972, 22487,
    18211, 12858, 11, 2643, 15167, 11, 32566, 4011, 318, 8761, 18675, 310, 3357, 1510,
    46, 30688, 63, 353, 17011, 4779, 8, 271, 332, 10071, 41372, 87363, 92217, 198,
    8068, 21473, 37715, 35160, 5122, 314, 6000, 1510, 43, 10, 16, 63, 6, 82,
    18569, 2972, 49, 17978, 11312, 332, 27193, 5499, 440, 6000, 1510, 43, 63, 6,
    82, 21966, 33303, 13, 198, 1511, 972, 22487, 829, 10313, 11, 3870, 7560, 271, 332,
    1073, 66538, 829, 7320, 92217, 198, 52782, 8427, 421, 22327, 1754, 6000, 579, 4393,
    2972, 49, 17978, 11312, 332, 91291, 974, 23683, 7575, 2957, 791, 6000, 748, 9640,
    10885, 4191, 1754, 12977, 1301, 13, 198, 1511, 972, 22487, 6937, 290, 16401, 11,
    11540, 290, 829, 7320, 318, 354, 35134, 8, 271, 13962, 38643, 2022, 594, 59542,
    286, 271, 332, 8589, 92217, 198, 760, 4751, 9885, 910, 7873, 1429, 310, 9845,
    2972, 4132, 477, 92217, 462, 34098, 18036, 1510, 4549, 382, 63, 27718, 80, 16451,
    19, 697, 4493, 4185, 31789, 364, 279, 2972, 82733, 2124, 93868, 321, 2136, 1510,
    636, 2933, 6982, 63, 4162, 279, 4581, 1788, 2972, 47, 19936, 54802, 19913, 332,
    364, 2400, 220, 18, 20, 33, 11988, 13, 198, 1511, 972, 22487, 4751, 7793, 11,
    50966, 271, 332, 82733, 2124, 92217, 198, 32, 542, 5917, 2625, 26388, 1510, 80,
    16451, 19, 697, 4493, 4185, 63, 28336, 45328, 1396, 23016, 4416, 318, 18, 2972,
    19661, 6738, 13224, 332, 478, 220, 16, 2972, 95088, 12, 51319, 6000, 93868, 2972,
    71432, 12, 48304, 93868, 2526, 2972, 24797, 36, 9714, 93868, 2526, 2972, 9235, 1898,
    40557, 748, 4821, 2972, 4132, 477, 332, 321, 6297, 6813, 1542, 303, 6283, 22756,
    13, 198, 1511, 972, 22487, 20701, 1558, 11, 13033, 1558, 271, 332, 4132, 477,
    92217, 198, 62253, 15796, 1881, 411, 4560, 321, 279, 2972, 8589, 332, 318, 429,
    1881, 279, 4778, 19954, 16240, 971, 263, 1752, 321, 279, 20181, 3726, 22806, 1752,
    8, 2785, 10661, 33625, 14454, 2924, 13, 198, 1511, 972, 22487, 55404, 11, 81259,
    271, 332, 62428, 92217, 198, 7090, 1510, 636, 2933, 6982, 63, 4162, 279, 4581,
    1788, 2972, 47, 19936, 54802, 19913, 332, 440, 1581, 974, 1043, 7789, 1172, 279,
    1788, 2972, 10327, 33256, 93868, 4800, 3008, 13909, 23314, 440, 411, 4560, 318, 37024,
    2835, 1510, 92937, 63, 948, 2420, 553, 198, 1511, 972, 22487, 41424, 11, 5604,
    271, 332, 51, 47248, 25045, 92217, 198, 7090, 1510, 636, 2933, 6982, 63, 4162,
    279, 4581, 1788, 2972, 47, 19936, 54802, 19913, 332, 440, 31349, 974, 1043, 7789,
    1172, 279, 1788, 2972, 10327, 33256, 93868, 4800, 15784, 279, 2972, 62428, 332, 748,
    30143, 7929, 2496, 39531, 2195, 839, 2272, 16184, 13, 198, 1511, 972, 22487, 1786,
    37208, 90448, 6982, 11, 32237, 25045, 271, 332, 1178, 35, 21059, 92217, 198, 760,
    41954, 2136, 27502, 3108, 27718, 26157, 12, 753, 67, 31789, 421, 10633, 4055, 6009,
    26931, 1510, 46, 30688, 63, 23683, 7575, 61610, 321, 54004, 3481, 1510, 48, 16451,
    19, 12, 18, 20, 33, 6481, 18, 33, 63, 16401, 4478, 1518, 31404, 279, 2972,
    47, 19936, 54802, 19913, 159034, 198, 1511, 972, 22487, 12977, 1228, 11, 11436, 1716,
    1358, 2, 16952, 59444, 27366, 1167, 19, 62, 15, 54802, 19913, 430, 343, 16,
    2100, 28336, 271, 1596, 8712, 1510, 39240, 27366, 43765, 16451, 19, 12, 18, 20,
    33, 6481, 18, 33, 11668, 38, 19913, 63, 27718, 48, 16451, 19, 12, 18, 20,
    33, 6481, 18, 33, 27325, 19, 62, 15, 75021, 1644, 7561, 22841, 1510, 16202,
    64, 22, 15, 9500, 53238, 17, 23, 18, 17, 17, 68, 18, 290, 16,
    16, 68, 17, 17, 19, 23, 19, 23, 24, 18, 21, 10481, 15, 620,
    8058, 21, 7561, 1510, 18, 17, 11, 16, 22, 16, 11, 17, 23, 19,
    11, 22, 21, 23, 63, 5639, 11, 21050, 12, 17, 20, 21, 1510, 20,
    68, 16, 16, 18, 20, 18, 5137, 15, 67, 19, 24, 16, 65, 18,
    24, 24, 66, 21, 22, 69, 21, 64, 17, 22, 3510, 732, 19, 15,
    20, 22, 19, 69, 18, 18, 67, 23, 20, 66, 23, 66, 21, 18,
    20, 24, 64, 18, 1795, 16, 24, 20, 16, 66, 20, 19, 16, 69,
    16, 24, 21, 31789, 430, 343, 16, 579, 2972, 47, 19936, 54802, 19913, 332,
    4598, 1056, 58986, 67194, 579, 21213, 1510, 4505, 27325, 19, 9802, 44272, 63, 71590,
    466, 1510, 59865, 19, 6645, 50, 27653, 1848, 264, 220, 19, 14944, 33, 21966,
    11, 1510, 39240, 27366, 1167, 19, 62, 15, 63, 13205, 279, 29754, 18394, 2397,
    17830, 517, 53566, 5346, 1510, 17241, 12756, 63, 310, 1510, 16, 13, 20, 19,
    14944, 33, 63, 318, 273, 2241, 3835, 16, 13, 24, 14944, 33, 18588, 1354,
    364, 1528, 321, 3835, 16, 11, 15, 20, 15, 3882, 2972, 18232, 1354, 5883,
    332, 15250, 8, 321, 10220, 220, 16, 16, 20, 314, 220, 16, 17, 15,
    2972, 49, 17978, 6009, 332, 74451, 303, 1510, 48, 19, 62, 15, 63, 5346,
    220, 20, 303, 1510, 48, 19, 62, 16, 7561, 9976, 2446, 81280, 263, 61369,
    16866, 321, 32680, 13, 271, 550, 20495, 290, 14147, 271, 12, 2972, 242332, 67194,
    1510, 4505, 27325, 19, 9802, 1063, 63, 593, 1510, 4505, 27325, 19, 9802, 1203,
    63, 318, 16, 16, 44, 10, 15400, 29478, 31230, 25, 4918, 220, 19, 14813,
    4131, 321, 21192, 3809, 3838, 18781, 11, 694, 1141, 2397, 17830, 517, 53566, 478,
    1510, 17241, 12756, 63, 57496, 1510, 17, 13, 17, 18, 4006, 17, 13, 18,
    23, 14944, 33, 63, 18588, 1354, 318, 9936, 1235, 2972, 18232, 1354, 5883, 332,
    8390, 43859, 8, 321, 1141, 2972, 49, 17978, 11312, 332, 6311, 220, 18, 4006,
    19, 2184, 4425, 19251, 27718, 59865, 19, 6645, 50, 7561, 1510, 48, 19, 9802,
    7561, 1510, 48, 20, 9802, 7561, 1510, 48, 21, 9802, 63, 681, 81288, 81280,
    263, 9705, 22373, 321, 6282, 34, 13,
)


class ParityGateError(RuntimeError):
    """Raised when Tier 2 or Tier 3 Parity (or Memory envelope) checks fail."""

LLAMA_LOGITS_CPP = r"""#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct CaptureTopK {
    int32_t cur_global_tok = 0;
    int32_t n_layers = 0;
    int32_t top_k = 0;
    std::vector<int32_t> flat;
    std::vector<uint8_t> seen;
};

static bool trace_topk_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (std::strncmp(t->name, "ffn_moe_topk-", 13) != 0) {
        return false;
    }
    if (ask) {
        return true;
    }
    auto * cap = static_cast<CaptureTopK *>(user_data);
    const int32_t layer = std::atoi(t->name + 13);
    if (layer < 0 || layer >= cap->n_layers || t->type != GGML_TYPE_I32 || !ggml_is_contiguous(t)) {
        return true;
    }
    const int64_t n = ggml_nelements(t);
    if (cap->top_k == 0) {
        cap->top_k = static_cast<int32_t>(n);
        cap->flat.resize(static_cast<size_t>(cap->seen.size()) * static_cast<size_t>(cap->top_k), -1);
    }
    if (n != cap->top_k) {
        return true;
    }
    const size_t idx =
        static_cast<size_t>(cap->cur_global_tok) * static_cast<size_t>(cap->n_layers) + static_cast<size_t>(layer);
    ggml_backend_tensor_get(
        t,
        cap->flat.data() + idx * static_cast<size_t>(cap->top_k),
        0,
        static_cast<size_t>(cap->top_k) * sizeof(int32_t));
    cap->seen[idx] = 1;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "usage: llama-logits model.gguf tokens.txt logits.f32 [--topk-out topk.bin] [--cpu]\n";
        return 1;
    }
    const char * model_path = argv[1];
    const char * tokens_path = argv[2];
    const char * logits_path = argv[3];
    const char * topk_path = nullptr;
    bool cpu_only = false;
    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--topk-out") == 0 && i + 1 < argc) {
            topk_path = argv[++i];
        } else {
            std::cerr << "unknown argument: " << argv[i] << "\n";
            return 1;
        }
    }

    std::ifstream input(tokens_path);
    std::ofstream output(logits_path, std::ios::binary);
    if (!input || !output) {
        std::cerr << "could not open token input or logits output\n";
        return 1;
    }

    std::vector<std::vector<llama_token>> prompts;
    size_t capacity = 0;
    size_t total_tokens = 0;
    for (std::string line; std::getline(input, line); ) {
        if (line.empty()) {
            continue;
        }
        std::istringstream row(line);
        std::vector<llama_token> tokens;
        for (llama_token token; row >> token; ) {
            tokens.push_back(token);
        }
        if (!row.eof() || tokens.empty()) {
            std::cerr << "invalid token input\n";
            return 1;
        }
        capacity = std::max(capacity, tokens.size());
        total_tokens += tokens.size();
        prompts.push_back(std::move(tokens));
    }
    if (capacity == 0 || input.bad()) {
        std::cerr << "could not read prompts\n";
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * message, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            std::fputs(message, stderr);
        }
    }, nullptr);

    if (!cpu_only) {
        if (const char * backend_dir = std::getenv("QWEN4_LLAMA_BACKEND_DIR")) {
            if (*backend_dir != '\0') {
                ggml_backend_load_all_from_path(backend_dir);
            }
        }
    }
    llama_backend_init();

    // Critical 4 GiB VRAM rule: keep non-expert layers on GPU, offload all Routed experts
    // to CPU, stream PLE lazily, and leave the MTP head unloaded.
    const llama_model_tensor_buft_override cpu_moe_overrides[] = {
        { R"(\.ffn_(gate|up|down)_exps\.weight$)", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_params = llama_model_default_params();
    if (cpu_only) {
        model_params.n_gpu_layers = 0;
        model_params.use_extra_bufts = false;
    } else {
        model_params.n_gpu_layers = 99;
        model_params.tensor_buft_overrides = cpu_moe_overrides;
    }
    model_params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    model_params.load_mtp = false;

    auto * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        // Older local llama.cpp builds (pre-qwen4 tokenizer pre-type registration) recognize
        // "qwen35" for vocab loading; llama-logits feeds token IDs directly without pre-tokenization.
        llama_model_kv_override pre_override[2] = {};
        pre_override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::snprintf(pre_override[0].key, sizeof(pre_override[0].key), "%s", "tokenizer.ggml.pre");
        std::snprintf(pre_override[0].val_str, sizeof(pre_override[0].val_str), "%s", "qwen35");
        pre_override[1].key[0] = '\0';
        model_params.kv_overrides = pre_override;
        model = llama_model_load_from_file(model_path, model_params);
    }
    if (!model) {
        std::cerr << "failed to load model\n";
        llama_backend_free();
        return 1;
    }

    const int32_t n_layers = llama_model_n_layer(model);
    CaptureTopK cap;
    cap.n_layers = n_layers;
    cap.seen.assign(total_tokens * static_cast<size_t>(n_layers), 0);

    auto params = llama_context_default_params();
    params.n_ctx = static_cast<uint32_t>(std::max<size_t>(capacity, 256));
    params.n_batch = 1;
    params.n_ubatch = 1;
    params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    params.offload_kqv = !cpu_only;
    params.op_offload = !cpu_only;
    if (topk_path != nullptr) {
        params.cb_eval = trace_topk_cb;
        params.cb_eval_user_data = &cap;
    }

    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        std::cerr << "failed to create context\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto * batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;

    int32_t gtok = 0;
    for (const auto & tokens : prompts) {
        if (!ok) {
            break;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < tokens.size() && ok; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab) {
                std::cerr << "token out of vocab range: " << tokens[i] << "\n";
                ok = false;
                break;
            }
            cap.cur_global_tok = gtok;
            const llama_pos pos = static_cast<llama_pos>(i);
            llama_batch_ext_clear(batch);
            const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (index < 0 ||
                !llama_batch_ext_set_pos(batch, index, &pos) ||
                !llama_batch_ext_set_output_logits(batch, index, true)) {
                ok = false;
                break;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                ok = false;
                break;
            }
            llama_synchronize(ctx);
            const float * logits = llama_get_logits_ith(ctx, 0);
            const auto bytes_to_write = static_cast<std::streamsize>(vocab) * sizeof(float);
            ok = logits != nullptr && static_cast<bool>(
                output.write(reinterpret_cast<const char *>(logits), bytes_to_write));
            ++gtok;
        }
    }

    if (ok && topk_path != nullptr) {
        for (size_t k = 0; k < cap.seen.size(); ++k) {
            if (cap.seen[k] == 0) {
                std::fprintf(stderr, "missing ffn_moe_topk capture at index %zu\n", k);
                ok = false;
                break;
            }
        }
        if (ok) {
            std::ofstream tf(topk_path, std::ios::binary);
            const int32_t hdr[4] = {
                0x5134544B,
                static_cast<int32_t>(total_tokens),
                n_layers,
                cap.top_k,
            };
            ok = static_cast<bool>(tf.write(reinterpret_cast<const char *>(hdr), sizeof(hdr))) &&
                 static_cast<bool>(tf.write(
                     reinterpret_cast<const char *>(cap.flat.data()),
                     static_cast<std::streamsize>(cap.flat.size()) * sizeof(int32_t))) &&
                 static_cast<bool>(tf.flush());
        }
    }

    if (batch) {
        llama_batch_ext_free(batch);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!ok || !output.flush()) {
        std::cerr << "failed to compute or write reference logits\n";
        return 1;
    }
    return 0;
}
"""


@dataclass(frozen=True)
class LlamaCppPaths:
    """Resolved paths for a local CUDA ``llama.cpp`` source and build tree."""

    root_dir: Path
    include_dir: Path
    ggml_include_dir: Path
    bin_dir: Path
    llama_bench: Path


def _cache_dir() -> Path:
    return Path(os.environ.get("QWEN4_SSD_CACHE_DIR") or (Path.home() / ".cache" / "qwen4_ssd")).expanduser()


def _discover_nvidia_lib_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path(sys.prefix) / "lib" / py_ver / "site-packages" / "nvidia",
        Path(sys.executable).resolve().parent.parent
        / "lib"
        / py_ver
        / "site-packages"
        / "nvidia",
    ]
    for nvidia_root in candidates:
        for sub in ("cuda_runtime", "cublas"):
            lib_dir = nvidia_root / sub / "lib"
            if lib_dir.is_dir() and lib_dir not in seen:
                seen.add(lib_dir)
                dirs.append(lib_dir)
    return dirs


def llama_subprocess_env(
    bin_dir: Path, *, base_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build subprocess environment with ``LD_LIBRARY_PATH`` and backend dir for CUDA ``llama.cpp``."""
    env = dict(os.environ if base_env is None else base_env)
    lib_entries = [str(bin_dir), *(str(p) for p in _discover_nvidia_lib_dirs())]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        lib_entries.extend(part for part in existing_ld.split(os.pathsep) if part)
    deduped: list[str] = []
    for entry in lib_entries:
        if entry not in deduped:
            deduped.append(entry)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(deduped)
    env["QWEN4_LLAMA_BACKEND_DIR"] = str(bin_dir)
    return env


def find_llama_cpp_paths(
    llama_cpp_dir: str | Path | None = None,
    *,
    build_if_missing: bool = False,
) -> LlamaCppPaths:
    """Locate (and optionally build ``llama-bench`` in) a local CUDA ``llama.cpp`` checkout."""
    raw = llama_cpp_dir or os.environ.get("QWEN4_LLAMA_CPP_DIR") or DEFAULT_LLAMA_CPP_DIR
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"llama.cpp directory not found: {root}")

    include_dir = root / "include"
    ggml_include_dir = root / "ggml" / "include"
    bin_dir = root / "build" / "bin"
    for required, desc in (
        (include_dir / "llama.h", "llama.h"),
        (ggml_include_dir / "ggml-backend.h", "ggml-backend.h"),
        (bin_dir / "libllama.so", "libllama.so"),
        (bin_dir / "libggml.so", "libggml.so"),
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing {desc} in local llama.cpp tree at {required}.")

    llama_bench = bin_dir / "llama-bench"
    if not llama_bench.is_file():
        build_dir = root / "build"
        if build_if_missing and (build_dir / "CMakeCache.txt").is_file():
            jobs = str(min(8, max(1, os.cpu_count() or 2)))
            subprocess.run(
                ["cmake", "--build", str(build_dir), "--target", "llama-bench", "-j", jobs],
                capture_output=True,
                text=True,
                check=True,
            )
        if not llama_bench.is_file():
            raise FileNotFoundError(f"Missing llama-bench binary at {llama_bench}.")

    return LlamaCppPaths(
        root_dir=root,
        include_dir=include_dir,
        ggml_include_dir=ggml_include_dir,
        bin_dir=bin_dir,
        llama_bench=llama_bench,
    )


def _compile_llama_tool(
    paths: LlamaCppPaths,
    name: str,
    source: str,
    *,
    libs: Sequence[str],
    extra_sources: Sequence[Path] = (),
    extra_includes: Sequence[Path] = (),
    cache_dir: Path | None = None,
) -> Path:
    """Compile a helper against the local ``llama.cpp`` build, atomically, into ``~/.cache/qwen4_ssd/``."""
    target_cache = (_cache_dir() if cache_dir is None else Path(cache_dir)).expanduser()
    key = hashlib.sha256(f"{source}\n{paths.bin_dir}".encode()).hexdigest()[:16]
    bin_path = target_cache / f"{name}_{platform.machine()}_{key}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path

    target_cache.mkdir(parents=True, exist_ok=True)
    unique = f"{os.getpid()}.{uuid.uuid4().hex}"
    tmp_cpp = target_cache / f".{name}_{unique}.cpp"
    tmp_bin = target_cache / f".{bin_path.name}.{unique}.tmp"
    try:
        tmp_cpp.write_text(source, encoding="utf-8")
        compile_cmd = ["g++", "-std=c++17", "-O2", "-DNDEBUG"]
        compile_cmd.extend(f"-I{d}" for d in (paths.include_dir, paths.ggml_include_dir, *extra_includes))
        compile_cmd.extend([str(tmp_cpp), *(str(src) for src in extra_sources)])
        compile_cmd.extend([f"-L{paths.bin_dir}", f"-Wl,-rpath,{paths.bin_dir}"])
        for nvidia_dir in _discover_nvidia_lib_dirs():
            compile_cmd.append(f"-Wl,-rpath,{nvidia_dir}")
            compile_cmd.append(f"-Wl,-rpath-link,{nvidia_dir}")
        compile_cmd.extend(f"-l{lib}" for lib in libs)
        if (paths.bin_dir / "libggml-base.so").is_file():
            compile_cmd.append("-lggml-base")
        compile_cmd.extend(["-o", str(tmp_bin)])
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        os.replace(tmp_bin, bin_path)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"g++ failed compiling {name}: {exc.stderr.strip()[-2000:]}") from exc
    finally:
        tmp_cpp.unlink(missing_ok=True)
        tmp_bin.unlink(missing_ok=True)
    return bin_path


def compile_llama_logits(paths: LlamaCppPaths, *, cache_dir: Path | None = None) -> Path:
    """Compile the embedded ``llama-logits`` helper."""
    return _compile_llama_tool(
        paths, "llama_logits", LLAMA_LOGITS_CPP, libs=("llama", "ggml"), cache_dir=cache_dir
    )


_LLAMA_BENCH_ANCHOR = "llama_model_params mparams = llama_model_default_params();\n"
_LLAMA_BENCH_PRE_OVERRIDE = """
        // The Pinned GGUF names a pre-tokenizer this build does not know. llama-bench only feeds token IDs.
        static llama_model_kv_override pre_override[2] = {};
        pre_override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(pre_override[0].key, sizeof(pre_override[0].key), "%s", "tokenizer.ggml.pre");
        snprintf(pre_override[0].val_str, sizeof(pre_override[0].val_str), "%s", "qwen35");
        mparams.kv_overrides = pre_override;
"""


def compile_llama_bench(paths: LlamaCppPaths, *, cache_dir: Path | None = None) -> Path:
    """Return a ``llama-bench`` that can load the Pinned GGUF.

    Builds the local ``llama-bench`` source with one added ``tokenizer.ggml.pre`` override.
    Returns the stock binary when the build tree has no patchable source.
    """
    tool_dir = paths.root_dir / "tools" / "llama-bench"
    source_path = tool_dir / "llama-bench.cpp"
    if not source_path.is_file() or not (paths.bin_dir / "libllama-common.so").is_file():
        return paths.llama_bench
    source = source_path.read_text(encoding="utf-8")
    if source.count(_LLAMA_BENCH_ANCHOR) != 1 or "tokenizer.ggml.pre" in source:
        return paths.llama_bench
    return _compile_llama_tool(
        paths,
        "llama_bench",
        source.replace(_LLAMA_BENCH_ANCHOR, _LLAMA_BENCH_ANCHOR + _LLAMA_BENCH_PRE_OVERRIDE),
        libs=("llama-common", "llama", "ggml"),
        extra_sources=(tool_dir / "main.cpp",),
        extra_includes=(paths.root_dir / "common", paths.root_dir / "vendor", tool_dir),
        cache_dir=cache_dir,
    )


def _as_2d_logits(logits: Any) -> np.ndarray:
    arr = np.asarray(logits.detach().float().cpu().numpy() if hasattr(logits, "detach") else logits)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _non_finite_parity_metrics(n_tokens: int, vocab_size: int, tie_margin: float) -> dict[str, Any]:
    return {
        "all_finite": False,
        "n_tokens": n_tokens,
        "vocab_size": vocab_size,
        "top1_agreement": None,
        "top5_agreement": None,
        "tie_margin_threshold": float(tie_margin),
        "non_tie_tokens": 0,
        "non_tie_top1_agreement": None,
        "tie_tokens": 0,
        "tie_top5_agreement": None,
        "effective_top1_with_tie_top5_agreement": None,
        "max_abs_error": None,
        "mean_abs_error": None,
        "p99_abs_error": None,
        "max_kl_div": None,
        "mean_kl_div": None,
        "min_cosine_similarity": None,
        "mean_cosine_similarity": None,
        "worst_token_index": None,
        "worst_token_detail": None,
    }


def compute_logit_parity_metrics(
    actual_logits: Any,
    reference_logits: Any,
    *,
    tie_margin: float = TIER2_TIE_MARGIN,
) -> dict[str, Any]:
    """Compute finite, top-1/top-5 with near-tie margin, abs error, KL, and cosine metrics in bounded RAM."""
    actual_2d = _as_2d_logits(actual_logits)
    ref_2d = _as_2d_logits(reference_logits)
    if actual_2d.shape != ref_2d.shape or actual_2d.ndim != 2 or actual_2d.shape[0] == 0:
        raise ValueError(f"Shape mismatch or empty logits: actual={actual_2d.shape}, ref={ref_2d.shape}")

    n_tokens, vocab_size = actual_2d.shape
    total_elems = n_tokens * vocab_size
    chunk_rows = 16
    k_top5 = min(5, vocab_size)

    top1_matches = np.empty((n_tokens,), dtype=bool)
    top5_hits = np.empty((n_tokens,), dtype=bool)
    margins = np.empty((n_tokens,), dtype=np.float64)
    kl_per_tok = np.empty((n_tokens,), dtype=np.float64)
    cos_per_tok = np.empty((n_tokens,), dtype=np.float64)
    per_tok_max_err = np.empty((n_tokens,), dtype=np.float64)
    worst_vocab_per_tok = np.empty((n_tokens,), dtype=np.int64)
    worst_ref_vals = np.empty((n_tokens,), dtype=np.float64)
    worst_act_vals = np.empty((n_tokens,), dtype=np.float64)
    actual_top1 = np.empty((n_tokens,), dtype=np.int64)
    ref_top1 = np.empty((n_tokens,), dtype=np.int64)
    sum_abs_err = 0.0

    # Keep p99_abs_error allocation in float32 for large matrices to avoid 2.5+ GiB RSS spikes.
    diff_dtype = np.float64 if total_elems <= 4_000_000 else np.float32
    abs_diff_buf = np.empty((n_tokens, vocab_size), dtype=diff_dtype)

    for start in range(0, n_tokens, chunk_rows):
        end = min(start + chunk_rows, n_tokens)
        a = np.asarray(actual_2d[start:end], dtype=np.float64)
        r = np.asarray(ref_2d[start:end], dtype=np.float64)
        if not (np.isfinite(a).all() and np.isfinite(r).all()):
            return _non_finite_parity_metrics(n_tokens, vocab_size, tie_margin)

        diff = np.abs(a - r)
        abs_diff_buf[start:end] = diff if diff_dtype is np.float64 else diff.astype(np.float32)
        sum_abs_err += float(diff.sum())
        max_col = np.argmax(diff, axis=1)
        row_ar = np.arange(end - start)
        per_tok_max_err[start:end] = diff[row_ar, max_col]
        worst_vocab_per_tok[start:end] = max_col
        worst_ref_vals[start:end] = r[row_ar, max_col]
        worst_act_vals[start:end] = a[row_ar, max_col]
        del diff

        c_act_t1 = np.argmax(a, axis=1)
        c_ref_t1 = np.argmax(r, axis=1)
        actual_top1[start:end] = c_act_t1
        ref_top1[start:end] = c_ref_t1
        top1_matches[start:end] = c_act_t1 == c_ref_t1

        c_act_top5 = np.argpartition(a, -k_top5, axis=1)[:, -k_top5:]
        top5_hits[start:end] = [c_ref_t1[i] in c_act_top5[i] for i in range(end - start)]

        if vocab_size >= 2:
            ref_top2_val = np.partition(r, -2, axis=1)[:, -2]
            ref_top1_val = r[row_ar, c_ref_t1]
            margins[start:end] = ref_top1_val - ref_top2_val
        else:
            margins[start:end] = float("inf")

        ref_max = np.max(r, axis=1, keepdims=True)
        act_max = np.max(a, axis=1, keepdims=True)
        ref_lse = ref_max + np.log(np.sum(np.exp(r - ref_max), axis=1, keepdims=True))
        act_lse = act_max + np.log(np.sum(np.exp(a - act_max), axis=1, keepdims=True))
        log_p_ref = r - ref_lse
        log_p_act = a - act_lse
        kl_per_tok[start:end] = np.maximum(0.0, np.sum(np.exp(log_p_ref) * (log_p_ref - log_p_act), axis=1))

        ref_norm = np.linalg.norm(r, axis=1)
        act_norm = np.linalg.norm(a, axis=1)
        denom = np.maximum(ref_norm * act_norm, 1e-12)
        cos_per_tok[start:end] = np.sum(r * a, axis=1) / denom

    top1_agreement = float(np.mean(top1_matches))
    top5_agreement = float(np.mean(top5_hits))
    non_tie_mask = margins >= tie_margin
    tie_mask = ~non_tie_mask
    non_tie_tokens = int(np.sum(non_tie_mask))
    tie_tokens = int(np.sum(tie_mask))
    non_tie_top1_agreement = float(np.mean(top1_matches[non_tie_mask])) if non_tie_tokens > 0 else None
    tie_top5_agreement = float(np.mean(top5_hits[tie_mask])) if tie_tokens > 0 else None
    effective_ok = top1_matches | (tie_mask & top5_hits)
    effective_agreement = float(np.mean(effective_ok))

    worst_idx = int(np.argmax(per_tok_max_err))
    p99_val = float(np.percentile(abs_diff_buf, 99.0))
    del abs_diff_buf

    return {
        "all_finite": True,
        "n_tokens": n_tokens,
        "vocab_size": vocab_size,
        "top1_agreement": top1_agreement,
        "top5_agreement": top5_agreement,
        "tie_margin_threshold": float(tie_margin),
        "non_tie_tokens": non_tie_tokens,
        "non_tie_top1_agreement": non_tie_top1_agreement,
        "tie_tokens": tie_tokens,
        "tie_top5_agreement": tie_top5_agreement,
        "effective_top1_with_tie_top5_agreement": effective_agreement,
        "max_abs_error": float(per_tok_max_err[worst_idx]),
        "mean_abs_error": float(sum_abs_err / total_elems),
        "p99_abs_error": p99_val,
        "max_kl_div": float(np.max(kl_per_tok)),
        "mean_kl_div": float(np.mean(kl_per_tok)),
        "min_cosine_similarity": float(np.min(cos_per_tok)),
        "mean_cosine_similarity": float(np.mean(cos_per_tok)),
        "worst_token_index": worst_idx,
        "worst_token_detail": {
            "token_index": worst_idx,
            "max_abs_error": float(per_tok_max_err[worst_idx]),
            "kl_div": float(kl_per_tok[worst_idx]),
            "cosine_similarity": float(cos_per_tok[worst_idx]),
            "ref_margin": float(margins[worst_idx]),
            "ref_top1_id": int(ref_top1[worst_idx]),
            "actual_top1_id": int(actual_top1[worst_idx]),
            "worst_logit_id": int(worst_vocab_per_tok[worst_idx]),
            "ref_worst_logit": float(worst_ref_vals[worst_idx]),
            "actual_worst_logit": float(worst_act_vals[worst_idx]),
        },
    }


def evaluate_tier2_router_check(
    disagreements: Sequence[Mapping[str, Any]],
    *,
    total_layer_tokens: int,
    max_prob_gap: float = TIER2_ROUTER_MAX_PROB_GAP,
    max_logit_gap: float = TIER2_ROUTER_MAX_LOGIT_GAP,
) -> dict[str, Any]:
    """Verify every router top-8 disagreement during same-expert replay occurs between near-tied experts."""
    failures: list[str] = []
    if total_layer_tokens <= 0:
        failures.append("No layer-token router evaluations recorded during Tier 2 replay.")
        return {
            "passed": False,
            "failures": failures,
            "max_prob_gap_threshold": float(max_prob_gap),
            "max_logit_gap_threshold": float(max_logit_gap),
            "total_layer_tokens": total_layer_tokens,
            "disagreement_count": len(disagreements),
            "disagreement_rate": 0.0,
            "max_prob_gap_observed": None,
            "p95_prob_gap": None,
            "median_prob_gap": None,
            "max_logit_gap_observed": None,
            "p95_logit_gap": None,
            "median_logit_gap": None,
            "max_llama_rank": None,
            "worst_disagreements": [],
        }

    prob_gaps = [float(d["prob_gap"]) for d in disagreements]
    logit_gaps = [float(d["logit_gap"]) for d in disagreements]
    ranks = [int(d["max_llama_rank"]) for d in disagreements]
    max_obs = max(prob_gaps) if prob_gaps else 0.0
    p95_obs = float(np.percentile(prob_gaps, 95.0)) if prob_gaps else 0.0
    med_obs = float(np.median(prob_gaps)) if prob_gaps else 0.0
    max_logit = max(logit_gaps) if logit_gaps else 0.0
    p95_logit = float(np.percentile(logit_gaps, 95.0)) if logit_gaps else 0.0
    med_logit = float(np.median(logit_gaps)) if logit_gaps else 0.0
    max_rank = max(ranks) if ranks else None

    if any(not (math.isfinite(g) and math.isfinite(lg)) for g, lg in zip(prob_gaps, logit_gaps, strict=True)):
        failures.append("Non-finite router gap observed during Tier 2 replay.")
    else:
        if max_obs > max_prob_gap:
            failures.append(
                f"router disagreement max_prob_gap {max_obs:.6f} > {max_prob_gap:.6f} (exceeds near-tie prob bound)"
            )
        if max_logit > max_logit_gap:
            failures.append(
                f"router disagreement max_logit_gap {max_logit:.6f} > {max_logit_gap:.6f} "
                "(exceeds near-tie logit bound)"
            )

    worst = sorted(
        disagreements,
        key=lambda d: (float(d["prob_gap"]), float(d["logit_gap"])),
        reverse=True,
    )[:5]
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "max_prob_gap_threshold": float(max_prob_gap),
        "max_logit_gap_threshold": float(max_logit_gap),
        "total_layer_tokens": int(total_layer_tokens),
        "disagreement_count": len(disagreements),
        "disagreement_rate": float(len(disagreements) / total_layer_tokens),
        "max_prob_gap_observed": max_obs,
        "p95_prob_gap": p95_obs,
        "median_prob_gap": med_obs,
        "max_logit_gap_observed": max_logit,
        "p95_logit_gap": p95_logit,
        "median_logit_gap": med_logit,
        "max_llama_rank": max_rank,
        "worst_disagreements": [dict(w) for w in worst],
    }


def evaluate_tier2_gate(
    metrics: dict[str, Any],
    *,
    min_cosine_similarity: float = TIER2_MIN_COSINE_SIMILARITY,
    tie_margin: float = TIER2_TIE_MARGIN,
) -> dict[str, Any]:
    """Enforce Tier 2 Parity: cosine >= 0.995 and top-1 (with top-5 fallback only when margin < 0.05)."""
    failures: list[str] = []
    if not metrics.get("all_finite", False):
        failures.append("Non-finite (NaN or Inf) logits detected in Tier 2 check.")
    else:
        min_cos = float(metrics["min_cosine_similarity"])
        if min_cos < min_cosine_similarity:
            failures.append(f"min_cosine_similarity {min_cos:.6f} < {min_cosine_similarity:.6f}")
        non_tie = metrics.get("non_tie_top1_agreement")
        if non_tie is not None and float(non_tie) < 1.0:
            failures.append(
                f"non_tie_top1_agreement {float(non_tie):.6f} < 1.000000 (margin >= {tie_margin:.2f})"
            )
        tie_top5 = metrics.get("tie_top5_agreement")
        if tie_top5 is not None and float(tie_top5) < 1.0:
            failures.append(
                f"tie_top5_agreement {float(tie_top5):.6f} < 1.000000 (margin < {tie_margin:.2f})"
            )
        eff = metrics.get("effective_top1_with_tie_top5_agreement")
        if eff is not None and float(eff) < 1.0 and not any("agreement" in f for f in failures):
            failures.append(f"effective_top1_with_tie_top5_agreement {float(eff):.6f} < 1.000000")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "min_cosine_similarity": float(min_cosine_similarity),
            "tie_margin": float(tie_margin),
            "non_tie_top1_agreement": 1.0,
            "tie_top5_agreement": 1.0,
        },
        "metrics": metrics,
    }


def check_memory_envelope(
    *,
    peak_vram_bytes: int,
    peak_rss_bytes: int,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Validate peak VRAM (<= 4 GiB) and host RSS (<= 6 GiB) against the Memory envelope."""
    mib = 1024 * 1024
    vram_ok = peak_vram_bytes <= max_vram_bytes
    rss_ok = peak_rss_bytes <= max_rss_bytes
    return {
        "peak_vram_bytes": int(peak_vram_bytes),
        "peak_vram_mib": round(peak_vram_bytes / mib, 2),
        "max_vram_bytes": int(max_vram_bytes),
        "max_vram_mib": round(max_vram_bytes / mib, 2),
        "peak_rss_bytes": int(peak_rss_bytes),
        "peak_rss_mib": round(peak_rss_bytes / mib, 2),
        "max_rss_bytes": int(max_rss_bytes),
        "max_rss_mib": round(max_rss_bytes / mib, 2),
        "vram_within_envelope": vram_ok,
        "rss_within_envelope": rss_ok,
        "within_envelope": vram_ok and rss_ok,
    }


def evaluate_tier3_gate(
    metrics: dict[str, Any],
    *,
    peak_vram_bytes: int,
    peak_rss_bytes: int,
    reset_replay_error: float | None = None,
    max_abs_diff: float = TIER3_MAX_ABS_DIFF,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Enforce Tier 3 Parity: exact greedy identity, max_abs_diff <= 1e-2, reset determinism, and Memory envelope."""
    failures: list[str] = []
    if not metrics.get("all_finite", False):
        failures.append("Non-finite (NaN or Inf) logits detected in Tier 3 check.")
    else:
        top1 = float(metrics["top1_agreement"])
        if top1 < 1.0:
            failures.append(f"top1_agreement {top1:.6f} < 1.000000 (greedy identity required)")
        abs_err = float(metrics["max_abs_error"])
        if abs_err > max_abs_diff:
            failures.append(f"max_abs_error {abs_err:.6f} > {max_abs_diff:.6f}")

    if reset_replay_error is not None:
        if not math.isfinite(reset_replay_error):
            failures.append("Non-finite reset_replay_error.")
        elif reset_replay_error > max_abs_diff:
            failures.append(f"reset_replay_error {reset_replay_error:.6f} > {max_abs_diff:.6f}")

    envelope = check_memory_envelope(
        peak_vram_bytes=peak_vram_bytes,
        peak_rss_bytes=peak_rss_bytes,
        max_vram_bytes=max_vram_bytes,
        max_rss_bytes=max_rss_bytes,
    )
    if not envelope["vram_within_envelope"]:
        failures.append(
            f"peak_vram_mib {envelope['peak_vram_mib']:.2f} > {envelope['max_vram_mib']:.2f} MiB"
        )
    if not envelope["rss_within_envelope"]:
        failures.append(
            f"peak_rss_mib {envelope['peak_rss_mib']:.2f} > {envelope['max_rss_mib']:.2f} MiB"
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "top1_agreement": 1.0,
            "max_abs_diff": float(max_abs_diff),
            "max_vram_bytes": int(max_vram_bytes),
            "max_rss_bytes": int(max_rss_bytes),
        },
        "metrics": metrics,
        "reset_replay_error": reset_replay_error,
        "memory_envelope": envelope,
    }


def enforce_parity_gates(tier2: Mapping[str, Any], tier3: Mapping[str, Any]) -> None:
    """Abort timed benchmarks unless both Tier 2 and Tier 3 Parity gates passed."""
    if not tier2.get("passed", False):
        raise ParityGateError(f"Tier 2 Parity gate failed: {tier2.get('failures')}")
    if not tier3.get("passed", False):
        raise ParityGateError(f"Tier 3 Parity gate failed: {tier3.get('failures')}")


_OOM_PATTERNS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cuda error: out of memory",
    "std::bad_alloc",
    "failed to allocate",
    "unable to allocate",
    "cannot allocate",
    "insufficient memory",
    "not enough memory",
    "oom",
)
_REFUSAL_PATTERNS = (
    "refus",
    "exceeds memory",
    "budget exceeded",
    "cannot fit",
    "memory envelope",
    "vram budget",
    "ram limit",
    "too small",
)


def baseline_llama_bench_command(
    llama_bench: str | Path,
    model_path: str | Path,
    *,
    repetitions: int = 3,
) -> list[str]:
    """Build Baseline ``llama-bench`` command with default offload flags."""
    return [
        str(llama_bench),
        "-m",
        str(model_path),
        "-p",
        "512",
        "-n",
        "128",
        "-d",
        "0,4096",
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]


def tuned_llama_bench_command(
    llama_bench: str | Path,
    model_path: str | Path,
    *,
    repetitions: int = 3,
) -> list[str]:
    """Build Tuned baseline ``llama-bench`` command with 4 GiB VRAM MoE CPU offload."""
    return [
        str(llama_bench),
        "-m",
        str(model_path),
        "-p",
        "512",
        "-n",
        "128",
        "-d",
        "0,4096",
        "-r",
        str(repetitions),
        "-ngl",
        "99",
        "-ot",
        r"\.ffn_(gate|up|down)_exps\.weight=CPU",
        "-fa",
        "1",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-lzm",
        "auto",
        "-o",
        "json",
    ]


# (cell id, llama-bench -p, -n, -d): the cells reported side by side with qwen4-ssd.
LLAMA_BENCH_CELLS = (("pp512_d0", 512, 0, 0), ("tg128_d0", 0, 128, 0), ("tg128_d4096", 0, 128, 4096))
LLAMA_BENCH_CELL_TIMEOUT_S = 1800.0


def detect_magnitude_binary() -> Path | None:
    """Return path to optional ``magnitude`` binary if installed on PATH."""
    found = shutil.which("magnitude")
    return Path(found) if found is not None else None


def read_proc_rss_bytes(pid: int | str = "self") -> tuple[int, int]:
    """Return ``(vm_rss_bytes, vm_hwm_bytes)`` from ``/proc/<pid>/status`` (0, 0 if unavailable)."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0
    rss = 0
    hwm = 0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                rss = int(parts[1]) * 1024
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                hwm = int(parts[1]) * 1024
    return rss, hwm


def _sample_gpu_used_bytes(pid: int | None = None) -> int:
    if shutil.which("nvidia-smi") is None:
        return 0
    try:
        if pid is not None:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    m = re.search(r"(\d+(?:\.\d+)?)", parts[1])
                    if m is not None:
                        return int(float(m.group(1)) * 1024 * 1024)
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        m = re.search(r"(\d+(?:\.\d+)?)", gpu_out.strip().splitlines()[0])
        return int(float(m.group(1)) * 1024 * 1024) if m is not None else 0
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return 0


def parse_llama_bench_json(stdout_text: str) -> dict[str, dict[str, Any]]:
    """Parse ``llama-bench -o json`` rows into canonical benchmark cells."""
    raw = json.loads(stdout_text)
    if not isinstance(raw, list):
        raise ValueError("Expected JSON list from llama-bench.")
    cells: dict[str, dict[str, Any]] = {}
    for row in raw:
        if not isinstance(row, dict):
            continue
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        n_depth = int(row.get("n_depth", 0))
        if n_gen > 0 and n_prompt == 0:
            cell_id = f"tg{n_gen}_d{n_depth}"
            n_tokens = n_gen
        elif n_prompt > 0 and n_gen == 0:
            cell_id = f"pp{n_prompt}_d{n_depth}"
            n_tokens = n_prompt
        else:
            cell_id = f"p{n_prompt}_g{n_gen}_d{n_depth}"
            n_tokens = max(n_prompt + n_gen, 1)

        samples_ns = row.get("samples_ns")
        if isinstance(samples_ns, list) and samples_ns:
            rates = [n_tokens * 1e9 / max(float(ns), 1.0) for ns in samples_ns]
        else:
            rates = [float(row["avg_ts"])] if "avg_ts" in row else []
        if not rates:
            continue
        cells[cell_id] = {
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "n_depth": n_depth,
            "samples_tok_s": rates,
            "median_tok_s": float(median(rates)),
            "mean_tok_s": float(mean(rates)),
            "min_tok_s": float(min(rates)),
            "max_tok_s": float(max(rates)),
            "avg_ts": float(row.get("avg_ts", mean(rates))),
            "type_k": row.get("type_k"),
            "type_v": row.get("type_v"),
        }
    return cells


def _classify_failure_status(combined_text: str, returncode: int) -> str:
    lower = combined_text.lower()
    if any(pat in lower for pat in _OOM_PATTERNS):
        return "oom"
    if any(pat in lower for pat in _REFUSAL_PATTERNS):
        return "refused"
    return "error" if returncode != 0 else "ok"


def run_baseline_benchmark(
    name: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 600.0,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
    monitor_gpu: bool = False,
) -> dict[str, Any]:
    """Run a baseline baseline in an isolated subprocess, capturing OOM/refusal/envelope breaches safely."""
    cmd_list = list(command)
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(os.environ if env is None else env),
        )
    except OSError as exc:
        return {
            "name": name,
            "available": False,
            "status": "error",
            "command": cmd_list,
            "returncode": None,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "peak_vram_bytes": 0,
            "peak_vram_mib": 0.0,
            "peak_rss_bytes": 0,
            "peak_rss_mib": 0.0,
            "within_envelope": True,
            "envelope_breach_reason": None,
            "stderr_excerpt": str(exc),
            "cells": {},
        }

    assert proc.stdout is not None and proc.stderr is not None
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _drain(stream: Any, sink: list[str]) -> None:
        for chunk in stream:
            sink.append(chunk)

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    stop_event = threading.Event()
    peak_rss_sampled = 0
    peak_vram_sampled = 0
    breach_reason: str | None = None
    timed_out = False
    baseline_vram = _sample_gpu_used_bytes() if monitor_gpu else 0

    def _monitor() -> None:
        nonlocal peak_rss_sampled, peak_vram_sampled, breach_reason, timed_out
        gpu_counter = 0
        while not stop_event.is_set():
            rss, hwm = read_proc_rss_bytes(proc.pid)
            peak_rss_sampled = max(peak_rss_sampled, rss, hwm)
            if peak_rss_sampled > max_rss_bytes:
                breach_reason = (
                    f"RSS {peak_rss_sampled / (1024 * 1024):.1f} MiB exceeded "
                    f"{max_rss_bytes / (1024 * 1024):.1f} MiB limit"
                )
                proc.terminate()
                break
            if monitor_gpu and gpu_counter % 4 == 0:
                used = _sample_gpu_used_bytes(proc.pid)
                delta = max(used - baseline_vram, used)
                peak_vram_sampled = max(peak_vram_sampled, delta)
                if peak_vram_sampled > max_vram_bytes:
                    breach_reason = (
                        f"VRAM {peak_vram_sampled / (1024 * 1024):.1f} MiB exceeded "
                        f"{max_vram_bytes / (1024 * 1024):.1f} MiB limit"
                    )
                    proc.terminate()
                    break
            gpu_counter += 1
            if (time.monotonic() - t0) > timeout_s:
                timed_out = True
                proc.terminate()
                break
            stop_event.wait(0.05)

    mon = threading.Thread(target=_monitor, daemon=True)
    mon.start()

    _, wait_status, rusage = os.wait4(proc.pid, 0)
    returncode = os.waitstatus_to_exitcode(wait_status)
    proc.returncode = returncode
    stop_event.set()
    mon.join(timeout=2.0)
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    proc.stdout.close()
    proc.stderr.close()

    peak_rss = max(peak_rss_sampled, int(rusage.ru_maxrss) * 1024)
    peak_vram = peak_vram_sampled
    if breach_reason is None:
        if peak_rss > max_rss_bytes:
            breach_reason = (
                f"RSS {peak_rss / (1024 * 1024):.1f} MiB exceeded {max_rss_bytes / (1024 * 1024):.1f} MiB limit"
            )
        elif peak_vram > max_vram_bytes:
            breach_reason = (
                f"VRAM {peak_vram / (1024 * 1024):.1f} MiB exceeded {max_vram_bytes / (1024 * 1024):.1f} MiB limit"
            )

    stdout_text = "".join(stdout_chunks)
    stderr_text = "".join(stderr_chunks)
    cells: dict[str, dict[str, Any]] = {}
    parse_error: str | None = None
    if breach_reason is None and not timed_out and returncode == 0:
        try:
            cells = parse_llama_bench_json(stdout_text)
            if not cells:
                parse_error = "Baseline returned exit 0 with empty benchmark rows."
        except (ValueError, json.JSONDecodeError) as exc:
            parse_error = f"Failed parsing baseline JSON output: {exc}"

    if breach_reason is not None:
        status = "envelope_breach"
    elif timed_out:
        status = "timeout"
    elif parse_error is not None:
        status = _classify_failure_status(f"{stderr_text}\n{parse_error}", 1)
    elif returncode != 0:
        status = _classify_failure_status(f"{stderr_text}\n{stdout_text}", returncode)
    else:
        status = "ok"

    excerpt_src = (stderr_text or parse_error or "").strip()
    if len(excerpt_src) > 1000:
        excerpt_src = excerpt_src[-1000:]

    mib = 1024 * 1024
    return {
        "name": name,
        "available": True,
        "status": status,
        "command": cmd_list,
        "returncode": returncode,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": round(peak_vram / mib, 2),
        "peak_rss_bytes": peak_rss,
        "peak_rss_mib": round(peak_rss / mib, 2),
        "within_envelope": breach_reason is None and peak_vram <= max_vram_bytes and peak_rss <= max_rss_bytes,
        "envelope_breach_reason": breach_reason,
        "stderr_excerpt": excerpt_src,
        "cells": cells,
    }


def _drop_page_cache(path: Path) -> None:
    """Evict a file from the page cache so an mmap reader is charged for its pages under its own cap."""
    if not path.is_file():
        return
    with path.open("rb") as handle:
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def run_llama_bench_cells(
    name: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = LLAMA_BENCH_CELL_TIMEOUT_S,
) -> dict[str, Any]:
    """Run one ``llama-bench`` process per cell so a slow or failed cell cannot erase the others.

    The overall ``status`` is ``ok`` only when every cell finished. An ``oom``, ``refused`` or
    ``error`` result at load time skips the remaining cells, which would fail the same way.
    """
    runs: dict[str, dict[str, Any]] = {}
    for cell_id, n_prompt, n_gen, n_depth in LLAMA_BENCH_CELLS:
        cmd = list(command)
        for flag, value in (("-p", n_prompt), ("-n", n_gen), ("-d", n_depth)):
            cmd[cmd.index(flag) + 1] = str(value)
        _log_stage(f"running {name} cell {cell_id}...")
        _drop_page_cache(Path(cmd[cmd.index("-m") + 1]))
        run = run_baseline_benchmark(name, cmd, env=env, monitor_gpu=True, timeout_s=timeout_s)
        _log_stage(f"{name} cell {cell_id}: {run['status']} in {run['elapsed_seconds']}s")
        runs[cell_id] = run
        if run["status"] in ("oom", "refused", "error"):
            break

    failed = [run for run in runs.values() if run["status"] != "ok"]
    merged = dict(failed[0] if failed else next(iter(runs.values())))
    cells: dict[str, Any] = {}
    for cell_id, run in runs.items():
        if cell_id in run["cells"]:
            cells[cell_id] = run["cells"][cell_id]
    for key in ("peak_vram_bytes", "peak_vram_mib", "peak_rss_bytes", "peak_rss_mib"):
        merged[key] = max(run[key] for run in runs.values())
    merged.update(
        cells=cells,
        cell_status={cell_id: run["status"] for cell_id, run in runs.items()},
        elapsed_seconds=round(sum(run["elapsed_seconds"] for run in runs.values()), 3),
        within_envelope=all(run["within_envelope"] for run in runs.values()),
    )
    return merged


def run_magnitude_benchmark(
    model_path: str | Path,
    *,
    repetitions: int = 3,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Run optional ``magnitude`` baseline if installed, otherwise record ``not_installed``."""
    binary = detect_magnitude_binary()
    if binary is None:
        return {
            "name": "magnitude",
            "available": False,
            "status": "not_installed",
            "command": None,
            "returncode": None,
            "elapsed_seconds": 0.0,
            "peak_vram_bytes": 0,
            "peak_vram_mib": 0.0,
            "peak_rss_bytes": 0,
            "peak_rss_mib": 0.0,
            "within_envelope": True,
            "envelope_breach_reason": None,
            "stderr_excerpt": "magnitude binary not found on PATH.",
            "cells": {},
        }
    return run_baseline_benchmark(
        "magnitude",
        [str(binary), "bench", "-m", str(model_path), "-r", str(repetitions), "--json"],
        max_vram_bytes=max_vram_bytes,
        max_rss_bytes=max_rss_bytes,
        monitor_gpu=True,
    )


def telemetry_from_engine_stats(
    stats: EngineStats,
    *,
    tokens: int,
    elapsed_seconds: float,
    vram_free_bytes: int | None = None,
    vram_total_bytes: int | None = None,
    proc_hwm_bytes: int = 0,
) -> dict[str, Any]:
    """Convert ``EngineStats`` + timing/memory info into a structured telemetry sample."""
    mib = 1024 * 1024
    peak_vram_bytes = int(stats.peak_vram_bytes)
    if vram_free_bytes is not None and vram_total_bytes is not None and vram_total_bytes >= vram_free_bytes:
        vram_used_bytes = vram_total_bytes - vram_free_bytes
    else:
        vram_used_bytes = peak_vram_bytes
    peak_rss_bytes = max(int(stats.peak_rss_bytes), int(proc_hwm_bytes))
    tok_s = float(tokens) / max(float(elapsed_seconds), 1e-9)
    return {
        "tokens": int(tokens),
        "elapsed_seconds": float(elapsed_seconds),
        "tok_s": tok_s,
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_mib": round(peak_vram_bytes / mib, 2),
        "vram_used_bytes": int(vram_used_bytes),
        "vram_used_mib": round(vram_used_bytes / mib, 2),
        "vram_free_mib": None if vram_free_bytes is None else round(vram_free_bytes / mib, 2),
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": round(peak_rss_bytes / mib, 2),
        "vram_hits": int(stats.vram_hits),
        "ram_hits": int(stats.ram_hits),
        "nvme_misses": int(stats.nvme_misses),
        "vram_hit_rate": float(stats.vram_hit_rate),
        "ram_hit_rate": float(stats.ram_hit_rate),
        "nvme_miss_rate": float(stats.nvme_miss_rate),
        "prefetch_issued": int(stats.prefetch_issued),
        "prefetch_hits": int(stats.prefetch_hits),
        "prefetch_hit_rate": float(stats.prefetch_hit_rate),
        "nvme_bytes_read": int(stats.nvme_bytes_read),
        "nvme_read_seconds": float(stats.nvme_read_seconds),
        "nvme_gb_s": float(stats.nvme_gb_s),
    }


def aggregate_telemetry_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Aggregate repeated telemetry samples into median/mean ``tok/s``, memory peaks, and cache rates."""
    if not samples:
        raise ValueError("Cannot aggregate empty telemetry sample list.")
    mib = 1024 * 1024
    rates = [float(s["tok_s"]) for s in samples]
    peak_vram = max(int(s.get("peak_vram_bytes", 0)) for s in samples)
    peak_vram_used = max(int(s.get("vram_used_bytes", s.get("peak_vram_bytes", 0))) for s in samples)
    peak_rss = max(int(s.get("peak_rss_bytes", 0)) for s in samples)

    vram_hits = sum(int(s.get("vram_hits", 0)) for s in samples)
    ram_hits = sum(int(s.get("ram_hits", 0)) for s in samples)
    nvme_misses = sum(int(s.get("nvme_misses", 0)) for s in samples)
    total_lookups = vram_hits + ram_hits + nvme_misses

    pf_issued = sum(int(s.get("prefetch_issued", 0)) for s in samples)
    pf_hits = sum(int(s.get("prefetch_hits", 0)) for s in samples)

    nvme_bytes = sum(int(s.get("nvme_bytes_read", 0)) for s in samples)
    nvme_secs = sum(float(s.get("nvme_read_seconds", 0.0)) for s in samples)

    return {
        "num_samples": len(samples),
        "samples_tok_s": rates,
        "median_tok_s": float(median(rates)),
        "mean_tok_s": float(mean(rates)),
        "min_tok_s": float(min(rates)),
        "max_tok_s": float(max(rates)),
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": round(peak_vram / mib, 2),
        "vram_used_bytes": peak_vram_used,
        "vram_used_mib": round(peak_vram_used / mib, 2),
        "peak_rss_bytes": peak_rss,
        "peak_rss_mib": round(peak_rss / mib, 2),
        "vram_hits": vram_hits,
        "ram_hits": ram_hits,
        "nvme_misses": nvme_misses,
        "vram_hit_rate": (vram_hits / total_lookups) if total_lookups > 0 else 0.0,
        "ram_hit_rate": (ram_hits / total_lookups) if total_lookups > 0 else 0.0,
        "nvme_miss_rate": (nvme_misses / total_lookups) if total_lookups > 0 else 0.0,
        "prefetch_issued": pf_issued,
        "prefetch_hits": pf_hits,
        "prefetch_hit_rate": (pf_hits / pf_issued) if pf_issued > 0 else 0.0,
        "nvme_bytes_read": nvme_bytes,
        "nvme_read_seconds": nvme_secs,
        "nvme_gb_s": ((nvme_bytes / 1e9) / nvme_secs) if nvme_secs > 0.0 else 0.0,
        "within_envelope": (
            peak_vram <= max_vram_bytes and peak_vram_used <= max_vram_bytes and peak_rss <= max_rss_bytes
        ),
    }


def _compute_comparisons(
    qwen4_cells: Mapping[str, Mapping[str, Any]],
    baselines: Mapping[str, Mapping[str, Any]],
) -> dict[str, float | None]:
    comparisons: dict[str, float | None] = {}
    cell_pairs = (
        ("cold_tg128_d0", "tg128_d0"),
        ("cold_tg128_d4096", "tg128_d4096"),
        ("warm_tg128_d0", "tg128_d0"),
        ("warm_tg128_d4096", "tg128_d4096"),
        ("pp512_d0", "pp512_d0"),
    )
    for q_cell, comp_cell in cell_pairs:
        q_rate = qwen4_cells.get(q_cell, {}).get("median_tok_s")
        for comp_key, comp_label in (
            ("llama-baseline", "llama_baseline"),
            ("llama-tuned", "llama_tuned"),
            ("magnitude", "magnitude"),
        ):
            comp = baselines.get(comp_key, {})
            cell_ok = comp.get("cell_status", {}).get(comp_cell, comp.get("status")) == "ok"
            if cell_ok and comp.get("within_envelope", True):
                c_rate = comp.get("cells", {}).get(comp_cell, {}).get("median_tok_s")
            else:
                c_rate = None
            ratio = (float(q_rate) / float(c_rate)) if (q_rate and c_rate and float(c_rate) > 0.0) else None
            comparisons[f"{q_cell}_vs_{comp_label}"] = ratio
    return comparisons


def build_benchmark_report(
    *,
    model_info: Mapping[str, Any],
    tier2_parity: Mapping[str, Any],
    tier3_parity: Mapping[str, Any],
    qwen4_ssd_cells: Mapping[str, Mapping[str, Any]] | None = None,
    ablations: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
    parity_only: bool = False,
) -> dict[str, Any]:
    """Assemble a Parity-gated JSON-serializable benchmark report."""
    enforce_parity_gates(tier2_parity, tier3_parity)
    cells_dict = dict(qwen4_ssd_cells or {})
    ablation_dict = {k: dict(v) for k, v in (ablations or {}).items()}
    comp_dict = {k: dict(v) for k, v in (baselines or {}).items()}
    return {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "parity_only": bool(parity_only),
        "memory_envelope": {
            "max_vram_bytes": MEMORY_ENVELOPE_VRAM_BYTES,
            "max_rss_bytes": MEMORY_ENVELOPE_RAM_BYTES,
        },
        # Every engine and baseline process runs inside this cgroup, so they share this host-memory cap.
        "cgroup_memory_max_bytes": cgroup_memory_max_bytes(),
        "model": dict(model_info),
        "parity": {
            "tier2": dict(tier2_parity),
            "tier3": dict(tier3_parity),
        },
        "qwen4_ssd": {
            "cells": cells_dict,
            "ablations": ablation_dict,
        },
        "baselines": comp_dict,
        "comparisons": _compute_comparisons(cells_dict, comp_dict),
    }


def _fmt_opt(val: Any, fmt: str = ".4f") -> str:
    return "-" if val is None else format(float(val), fmt)


def format_benchmark_report(report: Mapping[str, Any]) -> str:
    """Format Parity gate results, ``qwen4-ssd`` telemetry, ablations, and baseline rows."""
    t2 = report["parity"]["tier2"]
    t3 = report["parity"]["tier3"]
    t2m = t2.get("metrics", {})
    t3m = t3.get("metrics", {})
    t3env = t3.get("memory_envelope", {})
    cap = report.get("cgroup_memory_max_bytes")
    cap_text = f"{cap / 1024**2:.0f} MiB" if cap else "none"
    power = report.get("ac_power", {}).values()
    power_text = "BATTERY (timings understate speed)" if False in power else "mains" if True in power else "unknown"

    lines = [
        f"qwen4-ssd bench report ({report.get('model', {}).get('path', 'unknown')})",
        f"Host memory cap (cgroup memory.max, all engines): {cap_text}",
        f"Power: {power_text}",
        "",
        "Parity Gates:",
        (
            f"  Tier 2 (vs llama-logits): passed={t2.get('passed')} | "
            f"min_cos={_fmt_opt(t2m.get('min_cosine_similarity'), '.6f')} | "
            f"top1={_fmt_opt(t2m.get('top1_agreement'))} | "
            f"non_tie_top1={_fmt_opt(t2m.get('non_tie_top1_agreement'))} | "
            f"tie_top5={_fmt_opt(t2m.get('tie_top5_agreement'))} | "
            f"max_abs={_fmt_opt(t2m.get('max_abs_error'))}"
        ),
        (
            f"  Tier 3 (fast vs eager):   passed={t3.get('passed')} | "
            f"top1={_fmt_opt(t3m.get('top1_agreement'))} | "
            f"max_abs={_fmt_opt(t3m.get('max_abs_error'), '.6f')} | "
            f"reset_err={_fmt_opt(t3.get('reset_replay_error'), '.6f')} | "
            f"peak_vram={_fmt_opt(t3env.get('peak_vram_mib'), '.1f')} MiB | "
            f"peak_rss={_fmt_opt(t3env.get('peak_rss_mib'), '.1f')} MiB"
        ),
    ]
    if isinstance(t3.get("real_text"), Mapping):
        rt = t3["real_text"]
        rtm = rt.get("metrics", {})
        rtenv = rt.get("memory_envelope", {})
        lines.append(
            f"  Tier 3 (real text):       passed={rt.get('passed')} | "
            f"top1={_fmt_opt(rtm.get('top1_agreement'))} | "
            f"max_abs={_fmt_opt(rtm.get('max_abs_error'), '.6f')} | "
            f"reset_err={_fmt_opt(rt.get('reset_replay_error'), '.6f')} | "
            f"peak_vram={_fmt_opt(rtenv.get('peak_vram_mib'), '.1f')} MiB"
        )
    if isinstance(t3.get("pytorch_triton_replay"), Mapping):
        pt = t3["pytorch_triton_replay"]
        ptm = pt.get("metrics", {})
        ptrc = pt.get("router_check", {})
        lines.append(
            f"  Tier 3 (Triton vs PT):    passed={pt.get('passed')} | "
            f"top1={_fmt_opt(ptm.get('top1_agreement'))} | "
            f"max_abs={_fmt_opt(ptm.get('max_abs_error'), '.6f')} | "
            f"disagreements={ptrc.get('disagreement_count')}/{ptrc.get('total_layer_tokens')} | "
            f"max_prob_gap={_fmt_opt(ptrc.get('max_prob_gap_observed'), '.6f')}"
        )
    t2_rc = t2.get("router_check")
    if isinstance(t2_rc, Mapping):
        lines.append(
            f"  Tier 2 router check:      passed={t2_rc.get('passed')} | "
            f"disagreements={t2_rc.get('disagreement_count')}/{t2_rc.get('total_layer_tokens')} "
            f"({_fmt_opt(float(t2_rc.get('disagreement_rate', 0.0)) * 100.0, '.2f')}%) | "
            f"max_prob_gap={_fmt_opt(t2_rc.get('max_prob_gap_observed'), '.6f')}/"
            f"{_fmt_opt(t2_rc.get('max_prob_gap_threshold'), '.4f')} | "
            f"max_logit_gap={_fmt_opt(t2_rc.get('max_logit_gap_observed'), '.4f')}/"
            f"{_fmt_opt(t2_rc.get('max_logit_gap_threshold'), '.2f')}"
        )
    t2_free = t2.get("free_running", {}).get("metrics") if isinstance(t2.get("free_running"), Mapping) else None
    if isinstance(t2_free, Mapping):
        lines.append(
            f"  Tier 2 free-run (info):   min_cos={_fmt_opt(t2_free.get('min_cosine_similarity'), '.6f')} | "
            f"non_tie_top1={_fmt_opt(t2_free.get('non_tie_top1_agreement'))} | "
            f"max_abs={_fmt_opt(t2_free.get('max_abs_error'))}"
        )
    t2_cpu = t2.get("llama_cpu_vs_cuda")
    if isinstance(t2_cpu, Mapping) and t2_cpu.get("status") == "ok" and isinstance(t2_cpu.get("metrics"), Mapping):
        cm = t2_cpu["metrics"]
        lines.append(
            f"  llama CPU vs CUDA (info): min_cos={_fmt_opt(cm.get('min_cosine_similarity'), '.6f')} | "
            f"non_tie_top1={_fmt_opt(cm.get('non_tie_top1_agreement'))} | "
            f"max_abs={_fmt_opt(cm.get('max_abs_error'))}"
        )

    cells = report.get("qwen4_ssd", {}).get("cells", {})
    if cells:
        lines.extend(
            [
                "",
                "qwen4-ssd Timed Benchmarks:",
                (
                    f"  {'Cell':<20} {'tok/s':>8} {'VRAM(MiB)':>10} {'RSS(MiB)':>10} "
                    f"{'VRAM%':>7} {'RAM%':>7} {'NVMe%':>7} {'Pref%':>7} {'NVMe GB/s':>10}"
                ),
                "  " + "-" * 94,
            ]
        )
        for cid, row in cells.items():
            lines.append(
                f"  {cid:<20} {row['median_tok_s']:>8.2f} {row['peak_vram_mib']:>10.1f} "
                f"{row['peak_rss_mib']:>10.1f} {row['vram_hit_rate'] * 100:>6.1f}% "
                f"{row['ram_hit_rate'] * 100:>6.1f}% {row['nvme_miss_rate'] * 100:>6.1f}% "
                f"{row['prefetch_hit_rate'] * 100:>6.1f}% {row['nvme_gb_s']:>10.3f}"
            )

    ablations = report.get("qwen4_ssd", {}).get("ablations", {})
    if ablations:
        lines.extend(["", "Ablations:"])
        for mode_name, mode_cells in ablations.items():
            for cid, row in mode_cells.items():
                lines.append(
                    f"  {mode_name}/{cid}: {row['median_tok_s']:.2f} tok/s | "
                    f"VRAM {row['vram_hit_rate'] * 100:.1f}% | RAM {row['ram_hit_rate'] * 100:.1f}% | "
                    f"prefetch {row['prefetch_hit_rate'] * 100:.1f}% | NVMe {row['nvme_gb_s']:.3f} GB/s"
                )

    baselines = report.get("baselines", {})
    if baselines:
        lines.extend(["", "Baselines:"])
        for cname, cdata in baselines.items():
            status = str(cdata.get("status", "unknown"))
            if status == "ok":
                cell_str = ", ".join(
                    f"{cid}={crow['median_tok_s']:.2f} tok/s"
                    for cid, crow in cdata.get("cells", {}).items()
                )
                lines.append(
                    f"  {cname:<16} status={status} | peak_vram={cdata.get('peak_vram_mib', 0.0):.1f} MiB | "
                    f"peak_rss={cdata.get('peak_rss_mib', 0.0):.1f} MiB | {cell_str}"
                )
            else:
                reason = cdata.get("envelope_breach_reason") or cdata.get("stderr_excerpt") or ""
                finished = "".join(
                    f"{cid}={crow['median_tok_s']:.2f} tok/s, " for cid, crow in cdata.get("cells", {}).items()
                )
                lines.append(
                    f"  {cname:<16} status={status} | peak_vram={cdata.get('peak_vram_mib', 0.0):.1f} MiB | "
                    f"peak_rss={cdata.get('peak_rss_mib', 0.0):.1f} MiB | {finished}{reason[-120:]}"
                )
    return "\n".join(lines)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _collect_memory_usage(device: Any) -> dict[str, Any]:
    import torch

    peak_allocated = 0
    peak_reserved = 0
    vram_free: int | None = None
    vram_total: int | None = None
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        vram_free, vram_total = torch.cuda.mem_get_info(device)
    _, hwm = read_proc_rss_bytes("self")
    peak_rss = max(int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024, hwm)
    return {
        "peak_vram_bytes": max(peak_allocated, peak_reserved),
        "peak_vram_allocated_bytes": peak_allocated,
        "peak_vram_reserved_bytes": peak_reserved,
        "vram_free_bytes": vram_free,
        "vram_total_bytes": vram_total,
        "peak_rss_bytes": peak_rss,
    }


def _build_tier3_sequences(
    vocab_size: int,
    eos_token_id: int | None,
    *,
    tier3_depth: int,
    decode_len: int,
    prompt_kind: str = "random",
) -> tuple[list[int], list[int], list[int]]:
    import torch

    gen = torch.Generator(device="cpu").manual_seed(20261207)
    d0_len = min(16, max(4, decode_len))
    d0_tokens = [int(t) for t in torch.randint(0, vocab_size, (d0_len,), generator=gen).tolist()]
    if eos_token_id is not None and 0 <= eos_token_id < vocab_size:
        d0_tokens[min(2, d0_len - 1)] = eos_token_id
        if d0_len > 9:
            d0_tokens[9] = eos_token_id

    if prompt_kind == "real_text":
        need = tier3_depth + decode_len
        src = TIER3_REALTEXT_TOKENS
        if need > len(src):
            src = (src * ((need // len(src)) + 1))[:need]
        else:
            src = src[:need]
        toks = [int(t % vocab_size) if vocab_size < 200000 else int(t) for t in src]
        return d0_tokens, toks[:tier3_depth], toks[tier3_depth : tier3_depth + decode_len]

    if prompt_kind != "random":
        raise ValueError(f"Unsupported Tier 3 prompt_kind: {prompt_kind!r}")
    d_long_prefix = [int(t) for t in torch.randint(0, vocab_size, (tier3_depth,), generator=gen).tolist()]
    d_long_decode = [int(t) for t in torch.randint(0, vocab_size, (decode_len,), generator=gen).tolist()]
    if eos_token_id is not None and 0 <= eos_token_id < vocab_size:
        if tier3_depth > 11:
            d_long_prefix[11] = eos_token_id
        if decode_len > 2:
            d_long_decode[2] = eos_token_id
    return d0_tokens, d_long_prefix, d_long_decode


def _snapshot_state_cpu(state: Qwen4State) -> dict[str, Any]:
    from qwen4_ssd.state import DeltaNetState

    layer_snaps: list[dict[str, Any]] = []
    for layer_state in state.layer_states:
        if isinstance(layer_state, DeltaNetState):
            layer_snaps.append(
                {
                    "kind": "deltanet",
                    "conv_state": layer_state.conv_state.detach().cpu().clone(),
                    "recurrent_state": layer_state.recurrent_state.detach().cpu().clone(),
                    "ple_conv_state": (
                        None
                        if layer_state.ple_conv_state is None
                        else layer_state.ple_conv_state.detach().cpu().clone()
                    ),
                }
            )
        else:
            layer_snaps.append(
                {
                    "kind": "sparse_attn",
                    "k_cache": layer_state.k_cache.detach().cpu().clone(),
                    "v_cache": layer_state.v_cache.detach().cpu().clone(),
                    "compressed_k_cache": layer_state.compressed_k_cache.detach().cpu().clone(),
                    "tail_k": layer_state.tail_k.detach().cpu().clone(),
                    "tail_cos": layer_state.tail_cos.detach().cpu().clone(),
                    "tail_sin": layer_state.tail_sin.detach().cpu().clone(),
                }
            )
    return {
        "seq_len": int(state.seq_len),
        "ple_token_history": (
            None if state.ple_token_history is None else state.ple_token_history.detach().cpu().clone()
        ),
        "layers": layer_snaps,
    }


def _restore_state_from_cpu(state: Qwen4State, snapshot: Mapping[str, Any]) -> None:
    from qwen4_ssd.state import DeltaNetState

    state.seq_len = int(snapshot["seq_len"])
    state.position.fill_(state.seq_len)
    if state.ple_token_history is not None and snapshot["ple_token_history"] is not None:
        state.ple_token_history.copy_(snapshot["ple_token_history"])
    for layer_state, snap in zip(state.layer_states, snapshot["layers"], strict=True):
        if snap["kind"] == "deltanet":
            assert isinstance(layer_state, DeltaNetState)
            layer_state.conv_state.copy_(snap["conv_state"], non_blocking=False)
            layer_state.recurrent_state.copy_(snap["recurrent_state"], non_blocking=False)
            if layer_state.ple_conv_state is not None and snap["ple_conv_state"] is not None:
                layer_state.ple_conv_state.copy_(snap["ple_conv_state"], non_blocking=False)
        else:
            assert not isinstance(layer_state, DeltaNetState)
            layer_state.k_cache.copy_(snap["k_cache"], non_blocking=False)
            layer_state.v_cache.copy_(snap["v_cache"], non_blocking=False)
            layer_state.compressed_k_cache.copy_(snap["compressed_k_cache"], non_blocking=False)
            layer_state.tail_k.copy_(snap["tail_k"], non_blocking=False)
            layer_state.tail_cos.copy_(snap["tail_cos"], non_blocking=False)
            layer_state.tail_sin.copy_(snap["tail_sin"], non_blocking=False)


def _reset_sequence_preserving_cache(engine: Engine, snapshot: Mapping[str, Any]) -> None:
    from qwen4_ssd.engine import EngineStats

    _restore_state_from_cpu(engine.state, snapshot)
    if engine.residency is not None:
        engine.residency.reset()
    engine._stats = EngineStats()
    engine._nvme_bytes_offset = engine.model._nvme_bytes_read
    engine._nvme_seconds_offset = engine.model._nvme_read_seconds


def _log_stage(msg: str) -> None:
    print(f"[benchmark] {msg}", file=sys.stderr, flush=True)


def _verified_digest_for_path(model_path: Path, sha256: str | None) -> str | None:
    if sha256 is not None:
        return sha256.lower()
    if model_path.name == PINNED_Q4_0_GGUF.filename:
        return PINNED_Q4_0_GGUF.sha256.lower()
    return None


def _create_verified_receipt(
    model_path: Path,
    work_dir: Path,
    *,
    sha256: str | None,
) -> tuple[Path, str] | None:
    digest = _verified_digest_for_path(model_path, sha256)
    if digest is None or not model_path.is_file():
        return None
    st = model_path.stat()
    nonce = secrets.token_hex(16)
    receipt_path = work_dir / ".verified_gguf_receipt.json"
    payload = {
        "st_dev": int(st.st_dev),
        "st_ino": int(st.st_ino),
        "st_size": int(st.st_size),
        "st_mtime_ns": int(st.st_mtime_ns),
        "sha256": digest,
        "nonce": nonce,
    }
    fd = os.open(receipt_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload))
    return receipt_path, nonce


def _load_verified_stat_token(args: argparse.Namespace) -> tuple[int, int, int, int, str] | None:
    receipt_arg = getattr(args, "verified_receipt", None)
    env_nonce = os.environ.get("QWEN4_BENCH_VERIFIED_NONCE", "")
    if not receipt_arg or not env_nonce:
        return None
    receipt_path = Path(receipt_arg)
    if not receipt_path.is_file():
        return None
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    stored_nonce = str(payload.get("nonce", ""))
    if not stored_nonce or not hmac.compare_digest(env_nonce, stored_nonce):
        return None
    return (
        int(payload["st_dev"]),
        int(payload["st_ino"]),
        int(payload["st_size"]),
        int(payload["st_mtime_ns"]),
        str(payload["sha256"]).lower(),
    )


def _append_common_worker_args(
    w_args: list[str],
    *,
    device: str | None,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None,
) -> None:
    if device is not None:
        w_args.extend(["--device", device])
    if vram_cache_mb is not None:
        w_args.extend(["--vram-cache-mb", str(vram_cache_mb)])
    if ram_cache_mb is not None:
        w_args.extend(["--ram-cache-mb", str(ram_cache_mb)])
    if no_verify:
        w_args.append("--no-verify")
    if sha256 is not None:
        w_args.extend(["--sha256", sha256])
    if verified_receipt is not None and not no_verify:
        w_args.extend(["--verified-receipt", str(verified_receipt[0])])


def _load_llama_topk(path: str | Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    if len(raw) < 16:
        raise ValueError(f"Truncated Q4TK top-k file {path}: {len(raw)} bytes.")
    magic, n_tokens, n_layers, top_k = struct.unpack("<iiii", raw[:16])
    if magic != TOPK_TRACE_MAGIC:
        raise ValueError(f"Invalid Q4TK magic {hex(magic)} in {path}, expected {hex(TOPK_TRACE_MAGIC)}.")
    expected = 16 + n_tokens * n_layers * top_k * 4
    if len(raw) != expected:
        raise ValueError(f"Q4TK size mismatch in {path}: expected {expected} bytes, got {len(raw)}.")
    return np.frombuffer(raw[16:], dtype="<i4").reshape(n_tokens, n_layers, top_k)


def _run_tier2_eval_pass(
    engine: Any,
    prompts: Sequence[Mapping[str, Any]],
    *,
    vocab_size: int,
    prefill_chunk: int,
    save_dir: Path,
    prefix: str,
    llama_topk: np.ndarray | None = None,
    break_router: bool = False,
) -> tuple[dict[str, str], list[dict[str, Any]], int]:
    import torch
    import torch.nn.functional as F

    from qwen4_ssd.model import MoEBlock, _linear_dtype

    model = engine.model
    disagreements: list[dict[str, Any]] = []
    counts = [0]
    mode_box = [""]
    p_box = [0]
    offset_box = [0]
    orig_forwards: list[tuple[MoEBlock, Any]] = []

    if llama_topk is not None:
        for l_idx, layer in enumerate(model.layers):
            mlp = cast(MoEBlock, layer.mlp)
            orig_fwd = mlp.forward
            orig_route = mlp.route
            orig_forwards.append((mlp, orig_fwd))

            def _wrapped_fwd(
                hidden_states: torch.Tensor,
                *,
                residency: Any = None,
                layer_idx: int | None = None,
                _orig_fwd: Any = orig_fwd,
                _orig_route: Any = orig_route,
                _mlp: MoEBlock = mlp,
                _l: int = l_idx,
            ) -> torch.Tensor:
                seq_len = int(hidden_states.shape[0])
                start_tok = offset_box[0] + int(engine.state.seq_len)
                forced_np = llama_topk[start_tok : start_tok + seq_len, _l, :]
                forced_idx = torch.from_numpy(forced_np.copy()).to(device=hidden_states.device, dtype=torch.long)

                rlogits = _mlp.gate(hidden_states.to(_linear_dtype(_mlp.gate, hidden_states.dtype)))
                if break_router and _l == 0:
                    rlogits = torch.roll(rlogits, shifts=1, dims=-1)
                rprobs = F.softmax(rlogits, dim=-1, dtype=torch.float32)
                _, our_ti = torch.topk(rprobs, _mlp.top_k, dim=-1)

                probs_cpu = rprobs.detach().cpu().numpy()
                logits_cpu = rlogits.detach().float().cpu().numpy()
                our_cpu = our_ti.detach().cpu().numpy()
                base_pos = int(engine.state.seq_len)
                for row in range(seq_len):
                    s_our = set(int(x) for x in our_cpu[row].tolist())
                    s_llama = set(int(x) for x in forced_np[row].tolist())
                    if s_our != s_llama:
                        only_our = sorted(s_our - s_llama)
                        only_llama = sorted(s_llama - s_our)
                        p_our_max = max(float(probs_cpu[row, e]) for e in only_our)
                        p_llama_min = min(float(probs_cpu[row, e]) for e in only_llama)
                        z_our_max = max(float(logits_cpu[row, e]) for e in only_our)
                        z_llama_min = min(float(logits_cpu[row, e]) for e in only_llama)
                        ranks = np.argsort(-probs_cpu[row])
                        rank_map = {int(e): r for r, e in enumerate(ranks.tolist())}
                        disagreements.append(
                            {
                                "mode": mode_box[0],
                                "prompt_index": p_box[0],
                                "pos": base_pos + row,
                                "layer": _l,
                                "n_diff": len(only_our),
                                "prob_gap": p_our_max - p_llama_min,
                                "logit_gap": z_our_max - z_llama_min,
                                "max_llama_rank": max(rank_map[e] for e in only_llama),
                            }
                        )
                counts[0] += seq_len

                forced_weights = torch.gather(rprobs, -1, forced_idx)
                if _mlp.norm_topk_prob:
                    forced_weights = forced_weights / forced_weights.sum(dim=-1, keepdim=True)
                forced_weights_dt = forced_weights.to(rlogits.dtype)

                def _forced_route(_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return forced_weights_dt, forced_idx

                cast(Any, _mlp).route = _forced_route
                try:
                    return cast(torch.Tensor, _orig_fwd(hidden_states, residency=residency, layer_idx=layer_idx))
                finally:
                    cast(Any, _mlp).route = _orig_route

            mlp.forward = _wrapped_fwd  # type: ignore[method-assign]

    npy_paths: dict[str, str] = {}
    try:
        for mode_name in ("decode", "prefill_plus_decode", "full_prefill"):
            mode_box[0] = mode_name
            mode_chunks: list[np.ndarray] = []
            tok_offset = 0
            for p_idx, p in enumerate(prompts):
                toks = [int(t) for t in p["tokens"]]
                p_box[0] = p_idx
                offset_box[0] = tok_offset
                engine.reset()
                if mode_name == "decode":
                    arr = np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks], axis=0)
                elif mode_name == "prefill_plus_decode":
                    split = max(1, len(toks) // 2)
                    pre_part = engine.prefill(toks[:split], chunk_size=prefill_chunk).float().cpu().numpy()
                    dec_part = (
                        np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks[split:]], axis=0)
                        if split < len(toks)
                        else np.empty((0, vocab_size), dtype=np.float32)
                    )
                    arr = np.concatenate([pre_part, dec_part], axis=0)
                else:
                    arr = engine.prefill(toks, chunk_size=prefill_chunk).float().cpu().numpy()
                mode_chunks.append(arr.astype("<f4", copy=False))
                tok_offset += len(toks)
            mode_arr = np.concatenate(mode_chunks, axis=0).astype("<f4", copy=False)
            out_path = save_dir / f"{prefix}_{mode_name}.npy"
            cast(Any, np.save)(out_path, mode_arr)
            npy_paths[mode_name] = str(out_path)
            del mode_arr, mode_chunks
            _log_stage(f"tier2 saved {prefix}_{mode_name}.npy")
    finally:
        for mlp, orig_fwd in orig_forwards:
            mlp.forward = orig_fwd  # type: ignore[method-assign]

    return npy_paths, disagreements, counts[0]


def _worker_tier2(args: argparse.Namespace) -> int:
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf

    prompts: list[dict[str, Any]] = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    verified_token = _load_verified_stat_token(args)
    ref_topk_path = getattr(args, "ref_topk", None)
    llama_topk = _load_llama_topk(ref_topk_path) if ref_topk_path else None
    total_tokens = sum(len(p["tokens"]) for p in prompts)

    out_json = Path(args.out_json)
    save_dir = Path(args.save_dir) if getattr(args, "save_dir", None) else out_json.with_name(f"{out_json.stem}_logits")
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_out = Path(args.raw_out_json) if getattr(args, "raw_out_json", None) else (save_dir / "tier2_raw.json")

    with (
        _with_reference(
            load_gguf,
            True,
            args.model,
            device=device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=args.max_context,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            kv_dtype=torch.float32,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy="lfu",
            prefetch=True,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        ref_size = Path(args.ref_logits).stat().st_size
        expected_bytes = total_tokens * vocab_size * 4
        if ref_size != expected_bytes:
            raise RuntimeError(
                f"llama-logits output byte size mismatch: expected {expected_bytes}, got {ref_size}."
            )
        if llama_topk is not None:
            if llama_topk.shape[0] != total_tokens or llama_topk.shape[1] != model.config.num_hidden_layers:
                raise RuntimeError(
                    f"Q4TK shape {llama_topk.shape} incompatible with total_tokens={total_tokens}, "
                    f"layers={model.config.num_hidden_layers}."
                )
            free_npy, _, _ = _run_tier2_eval_pass(
                engine,
                prompts,
                vocab_size=vocab_size,
                prefill_chunk=prefill_chunk,
                save_dir=save_dir,
                prefix="free",
                llama_topk=None,
            )
            replay_npy, disagreements, total_layer_tokens = _run_tier2_eval_pass(
                engine,
                prompts,
                vocab_size=vocab_size,
                prefill_chunk=prefill_chunk,
                save_dir=save_dir,
                prefix="replay",
                llama_topk=llama_topk,
                break_router=bool(getattr(args, "break_router", False)),
            )
        else:
            free_npy = {}
            replay_npy, disagreements, total_layer_tokens = _run_tier2_eval_pass(
                engine,
                prompts,
                vocab_size=vocab_size,
                prefill_chunk=prefill_chunk,
                save_dir=save_dir,
                prefix="replay",
                llama_topk=None,
            )

        mem = _collect_memory_usage(engine.device)

    raw_payload = {
        "prompts": prompts,
        "vocab_size": vocab_size,
        "total_tokens": total_tokens,
        "ref_logits": str(args.ref_logits),
        "cpu_logits": str(args.cpu_logits) if getattr(args, "cpu_logits", None) else None,
        "has_replay": llama_topk is not None,
        "replay_npy": replay_npy,
        "free_npy": free_npy,
        "router_disagreements": disagreements,
        "total_layer_tokens": total_layer_tokens,
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=mem["peak_vram_bytes"],
            peak_rss_bytes=mem["peak_rss_bytes"],
        ),
    }
    raw_out.write_text(json.dumps(raw_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if bool(getattr(args, "raw_only", False)):
        return 0

    del model, engine
    gc.collect()
    score_res = _run_python_worker(
        ["--worker", "tier2-score", "--raw-json", str(raw_out), "--out-json", str(out_json)]
    )
    if out_json.is_file():
        return score_res.returncode
    raise RuntimeError(
        f"Tier 2 scoring subprocess failed (rc={score_res.returncode}): "
        f"{(score_res.stderr or score_res.stdout).strip()[-1000:]}"
    )


def _worker_tier2_score(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.raw_json).read_text(encoding="utf-8"))
    prompts: list[dict[str, Any]] = raw["prompts"]
    vocab_size = int(raw["vocab_size"])
    total_tokens = int(raw["total_tokens"])
    ref_raw = Path(raw["ref_logits"]).read_bytes()
    ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_tokens, vocab_size)

    replay_npy: dict[str, str] = raw["replay_npy"]
    decode_arr = np.load(replay_npy["decode"])
    pre_dec_arr = np.load(replay_npy["prefill_plus_decode"])
    full_pre_arr = np.load(replay_npy["full_prefill"])

    per_prompt: list[dict[str, Any]] = []
    offset = 0
    for p in prompts:
        n_tok = len(p["tokens"])
        p_ref = ref_all[offset : offset + n_tok]
        per_prompt.append(
            {
                "name": p["name"],
                "decode": compute_logit_parity_metrics(decode_arr[offset : offset + n_tok], p_ref),
                "prefill_plus_decode": compute_logit_parity_metrics(pre_dec_arr[offset : offset + n_tok], p_ref),
                "full_prefill": compute_logit_parity_metrics(full_pre_arr[offset : offset + n_tok], p_ref),
            }
        )
        offset += n_tok

    decode_gate = evaluate_tier2_gate(compute_logit_parity_metrics(decode_arr, ref_all))
    pre_dec_gate = evaluate_tier2_gate(compute_logit_parity_metrics(pre_dec_arr, ref_all))
    full_pre_gate = evaluate_tier2_gate(compute_logit_parity_metrics(full_pre_arr, ref_all))
    all_actual = np.concatenate([decode_arr, pre_dec_arr, full_pre_arr], axis=0)
    del decode_arr, pre_dec_arr, full_pre_arr
    gc.collect()
    all_ref = np.concatenate([ref_all, ref_all, ref_all], axis=0)
    overall_gate = evaluate_tier2_gate(compute_logit_parity_metrics(all_actual, all_ref))
    del all_actual, all_ref
    gc.collect()

    for label, subgate in (
        ("decode", decode_gate),
        ("prefill_plus_decode", pre_dec_gate),
        ("full_prefill", full_pre_gate),
    ):
        if not subgate["passed"]:
            overall_gate["passed"] = False
            for msg in subgate["failures"]:
                overall_gate["failures"].append(f"[{label}] {msg}")

    if raw.get("has_replay", False):
        overall_gate["replay_mode"] = "same_expert_ids"
        router_check = evaluate_tier2_router_check(
            raw["router_disagreements"],
            total_layer_tokens=int(raw["total_layer_tokens"]),
        )
        overall_gate["router_check"] = router_check
        if not router_check["passed"]:
            overall_gate["passed"] = False
            for msg in router_check["failures"]:
                overall_gate["failures"].append(f"[router] {msg}")

    free_npy: dict[str, str] = raw.get("free_npy") or {}
    if free_npy:
        f_dec = np.load(free_npy["decode"])
        f_ppd = np.load(free_npy["prefill_plus_decode"])
        f_full = np.load(free_npy["full_prefill"])
        f_dec_m = compute_logit_parity_metrics(f_dec, ref_all)
        f_ppd_m = compute_logit_parity_metrics(f_ppd, ref_all)
        f_full_m = compute_logit_parity_metrics(f_full, ref_all)
        f_all = np.concatenate([f_dec, f_ppd, f_full], axis=0)
        del f_dec, f_ppd, f_full
        gc.collect()
        f_ref_all = np.concatenate([ref_all, ref_all, ref_all], axis=0)
        overall_gate["free_running"] = {
            "metrics": compute_logit_parity_metrics(f_all, f_ref_all),
            "decode_metrics": f_dec_m,
            "prefill_plus_decode_metrics": f_ppd_m,
            "full_prefill_metrics": f_full_m,
        }
        del f_all, f_ref_all
        gc.collect()

    cpu_logits_path = raw.get("cpu_logits")
    if cpu_logits_path and Path(cpu_logits_path).is_file():
        cpu_raw = Path(cpu_logits_path).read_bytes()
        if len(cpu_raw) == len(ref_raw):
            cpu_arr = np.frombuffer(cpu_raw, dtype="<f4").reshape(total_tokens, vocab_size)
            overall_gate["llama_cpu_vs_cuda"] = {
                "status": "ok",
                "metrics": compute_logit_parity_metrics(cpu_arr, ref_all),
            }

    envelope = dict(raw["memory_envelope"])
    if not envelope["within_envelope"]:
        overall_gate["passed"] = False
        overall_gate["failures"].append(
            f"Tier 2 worker breached Memory envelope: VRAM={envelope['peak_vram_mib']:.1f} MiB, "
            f"RSS={envelope['peak_rss_mib']:.1f} MiB"
        )
    overall_gate["decode_metrics"] = decode_gate["metrics"]
    overall_gate["prefill_plus_decode_metrics"] = pre_dec_gate["metrics"]
    overall_gate["full_prefill_metrics"] = full_pre_gate["metrics"]
    overall_gate["per_prompt"] = per_prompt
    overall_gate["memory_envelope"] = envelope

    Path(args.out_json).write_text(json.dumps(overall_gate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if overall_gate["passed"] else 1


def _per_token_diff_rows(actual: np.ndarray, ref: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(int(actual.shape[0])):
        row_m = compute_logit_parity_metrics(actual[i : i + 1], ref[i : i + 1])
        det = row_m["worst_token_detail"]
        rows.append(
            {
                "pos": i,
                "cosine_similarity": float(row_m["min_cosine_similarity"]),
                "max_abs_error": float(det["max_abs_error"]),
                "kl_div": float(det["kl_div"]),
                "ref_top1_id": int(det["ref_top1_id"]),
                "actual_top1_id": int(det["actual_top1_id"]),
                "top1_match": bool(det["ref_top1_id"] == det["actual_top1_id"]),
                "ref_margin": float(det["ref_margin"]),
            }
        )
    return rows


def _attach_layer_trace_hooks(
    model: Any,
    prefix: str,
    trace_buf: dict[str, dict[int, list[np.ndarray]]],
) -> list[Any]:
    import torch
    import torch.nn.functional as F

    hooks: list[Any] = []
    for l_idx, layer_mod in enumerate(model.layers):
        mlp_in_list = trace_buf[f"{prefix}_mlp_in"].setdefault(l_idx, [])
        mlp_out_list = trace_buf[f"{prefix}_mlp_out"].setdefault(l_idx, [])
        layer_out_list = trace_buf[f"{prefix}_layer_out"].setdefault(l_idx, [])
        attn_out_list = trace_buf[f"{prefix}_attn_out"].setdefault(l_idx, [])
        topk_list = trace_buf[f"{prefix}_topk"].setdefault(l_idx, [])
        margin_list = trace_buf[f"{prefix}_margin9"].setdefault(l_idx, [])
        ple_out_list = trace_buf[f"{prefix}_ple_out"].setdefault(l_idx, [])
        ple_in_list = trace_buf[f"{prefix}_ple_emb"].setdefault(l_idx, [])

        def _mlp_hook(
            mod: Any,
            inputs: tuple[Any, ...],
            output: Any,
            in_dst: list[np.ndarray] = mlp_in_list,
            out_dst: list[np.ndarray] = mlp_out_list,
            topk_dst: list[np.ndarray] = topk_list,
            margin_dst: list[np.ndarray] = margin_list,
        ) -> None:
            x_in = inputs[0].detach()
            in_dst.append(x_in.float().cpu().numpy())
            out_dst.append(output.detach().float().cpu().numpy())
            logits = mod.gate(x_in.to(mod.gate.weight.dtype))
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            k9 = min(9, int(probs.shape[-1]))
            tw, ti = torch.topk(probs, k9, dim=-1)
            topk_dst.append(ti[:, : min(8, k9)].to(torch.int32).cpu().numpy())
            gap = (tw[:, 7] - tw[:, 8]) if k9 >= 9 else torch.zeros((int(tw.shape[0]),), dtype=torch.float32)
            margin_dst.append(gap.float().cpu().numpy())

        def _layer_hook(
            _mod: Any,
            _inputs: tuple[Any, ...],
            output: Any,
            dst: list[np.ndarray] = layer_out_list,
        ) -> None:
            dst.append(output.detach().float().cpu().numpy())

        def _attn_hook(
            _mod: Any,
            _inputs: tuple[Any, ...],
            output: Any,
            dst: list[np.ndarray] = attn_out_list,
        ) -> None:
            dst.append(output.detach().float().cpu().numpy())

        hooks.append(cast(Any, layer_mod).mlp.register_forward_hook(_mlp_hook))
        hooks.append(cast(Any, layer_mod).register_forward_hook(_layer_hook))
        attn_sub = getattr(layer_mod, "linear_attn", None) or getattr(layer_mod, "self_attn", None)
        if attn_sub is not None:
            hooks.append(cast(Any, attn_sub).register_forward_hook(_attn_hook))
        ple_sub = getattr(layer_mod, "ple", None)
        if ple_sub is not None:
            def _ple_hook(
                _mod: Any,
                inputs: tuple[Any, ...],
                output: Any,
                emb_dst: list[np.ndarray] = ple_in_list,
                out_dst: list[np.ndarray] = ple_out_list,
            ) -> None:
                emb_dst.append(inputs[1].detach().float().cpu().numpy())
                out_dst.append(output.detach().float().cpu().numpy())

            hooks.append(cast(Any, ple_sub).register_forward_hook(_ple_hook))
    return hooks


def _worker_tier2_diag(args: argparse.Namespace) -> int:
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf

    prompts: list[dict[str, Any]] = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    ref_raw = Path(args.ref_logits).read_bytes()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    verified_token = _load_verified_stat_token(args)

    diag_modes = {
        "cached_triton": (True, True),
        "cached_pytorch": (False, True),
        "eager_triton": (True, False),
        "eager_pytorch": (False, False),
    }
    use_triton, residency = diag_modes[args.diag_mode]
    prefetch = (not args.no_prefetch) and residency

    selected_indices = (
        [int(x.strip()) for x in args.prompt_indices.split(",") if x.strip()]
        if args.prompt_indices
        else list(range(len(prompts)))
    )
    for idx in selected_indices:
        if idx < 0 or idx >= len(prompts):
            raise ValueError(f"--prompt-indices out of range: {idx} (n_prompts={len(prompts)})")

    compare_data = np.load(args.compare_npz) if args.compare_npz else None
    trace_layers = bool(getattr(args, "trace_layers", False))
    total_tokens = sum(len(p["tokens"]) for p in prompts)
    offsets: list[int] = []
    cur = 0
    for p in prompts:
        offsets.append(cur)
        cur += len(p["tokens"])

    diag_dtype = torch.float32 if getattr(args, "diag_dtype", "float32") == "float32" else torch.bfloat16
    _log_stage(
        f"tier2-diag start mode={args.diag_mode} dtype={diag_dtype} triton={use_triton} residency={residency} "
        f"vram_cache_mb={args.vram_cache_mb} ram_cache_mb={args.ram_cache_mb}"
    )
    t_load0 = time.perf_counter()
    saved_arrays: dict[str, np.ndarray] = {}
    prompt_reports: list[dict[str, Any]] = []

    with (
        _with_reference(
            load_gguf,
            use_triton,
            args.model,
            device=device,
            dtype=diag_dtype,
            max_seq_len=args.max_context,
            residency=residency,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            residency=residency,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        expected_bytes = total_tokens * vocab_size * 4
        if len(ref_raw) != expected_bytes:
            raise RuntimeError(
                f"llama-logits output byte size mismatch: expected {expected_bytes}, got {len(ref_raw)}."
            )
        ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_tokens, vocab_size)
        slots_info = (
            f"vram_slots={engine.residency.vram_slots} ram_slots={engine.residency.ram_slots}"
            if engine.residency is not None
            else "residency=off"
        )
        _log_stage(f"tier2-diag loaded in {time.perf_counter() - t_load0:.1f}s ({slots_info})")

        for p_idx in selected_indices:
            p = prompts[p_idx]
            full_toks = [int(t) for t in p["tokens"]]
            n_tok = len(full_toks) if args.max_tokens is None else min(len(full_toks), int(args.max_tokens))
            toks = full_toks[:n_tok]
            p_ref = ref_all[offsets[p_idx] : offsets[p_idx] + n_tok]

            _log_stage(f"tier2-diag prompt={p_idx} ({p['name']}) n_tok={n_tok} running decode...")
            trace_buf: dict[str, dict[int, list[np.ndarray]]] = {
                "dec_mlp_in": {},
                "dec_mlp_out": {},
                "dec_layer_out": {},
                "dec_attn_out": {},
                "dec_topk": {},
                "dec_margin9": {},
                "dec_ple_out": {},
                "dec_ple_emb": {},
                "pre_mlp_in": {},
                "pre_mlp_out": {},
                "pre_layer_out": {},
                "pre_attn_out": {},
                "pre_topk": {},
                "pre_margin9": {},
                "pre_ple_out": {},
                "pre_ple_emb": {},
            }
            hooks: list[Any] = _attach_layer_trace_hooks(model, "dec", trace_buf) if trace_layers else []
            try:
                engine.reset()
                dec_rows: list[np.ndarray] = []
                for ti, tok in enumerate(toks):
                    t_step = time.perf_counter()
                    row = engine.decode_step(tok).float().cpu().numpy()
                    dec_rows.append(row)
                    r0 = _per_token_diff_rows(row[None, :], p_ref[ti : ti + 1])[0]
                    _log_stage(
                        f"tier2-diag p={p_idx} dec tok[{ti:2d}]={tok} ({time.perf_counter() - t_step:.2f}s) "
                        f"cos={r0['cosine_similarity']:.6f} max_abs={r0['max_abs_error']:.3f} "
                        f"top1={r0['actual_top1_id']} vs {r0['ref_top1_id']} (eq={r0['top1_match']})"
                    )
                p_dec = np.stack(dec_rows, axis=0)

                for hk in hooks:
                    hk.remove()
                hooks.clear()

                split = max(1, n_tok // 2)
                _log_stage(f"tier2-diag prompt={p_idx} running prefill_plus_decode split={split}...")
                engine.reset()
                pre_part = engine.prefill(toks[:split], chunk_size=prefill_chunk).float().cpu().numpy()
                dec_part = (
                    np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks[split:]], axis=0)
                    if split < n_tok
                    else np.empty((0, vocab_size), dtype=np.float32)
                )
                p_pre_dec = np.concatenate([pre_part, dec_part], axis=0)

                if trace_layers:
                    hooks.extend(_attach_layer_trace_hooks(model, "pre", trace_buf))

                _log_stage(f"tier2-diag prompt={p_idx} running full_prefill...")
                engine.reset()
                p_full_pre = engine.prefill(toks, chunk_size=prefill_chunk).float().cpu().numpy()
            finally:
                for hk in hooks:
                    hk.remove()

            dec_vs_ref_rows = _per_token_diff_rows(p_dec, p_ref)
            pre_vs_ref_rows = _per_token_diff_rows(p_full_pre, p_ref)
            pre_dec_vs_ref_rows = _per_token_diff_rows(p_pre_dec, p_ref)
            pre_vs_dec_rows = _per_token_diff_rows(p_full_pre, p_dec)
            pre_dec_vs_dec_rows = _per_token_diff_rows(p_pre_dec, p_dec)

            for ti in range(n_tok):
                _log_stage(
                    f"tier2-diag p={p_idx} summary[{ti:2d}] "
                    f"dec_ref={dec_vs_ref_rows[ti]['cosine_similarity']:.5f} "
                    f"pre_ref={pre_vs_ref_rows[ti]['cosine_similarity']:.5f} "
                    f"pre_dec={pre_vs_dec_rows[ti]['cosine_similarity']:.5f} "
                    f"(max_abs_pd={pre_vs_dec_rows[ti]['max_abs_error']:.4f}, "
                    f"eq_pd={pre_vs_dec_rows[ti]['top1_match']})"
                )

            p_entry: dict[str, Any] = {
                "prompt_index": p_idx,
                "name": p["name"],
                "tokens": toks,
                "decode_vs_ref_summary": compute_logit_parity_metrics(p_dec, p_ref),
                "prefill_vs_ref_summary": compute_logit_parity_metrics(p_full_pre, p_ref),
                "prefill_plus_decode_vs_ref_summary": compute_logit_parity_metrics(p_pre_dec, p_ref),
                "prefill_vs_decode_summary": compute_logit_parity_metrics(p_full_pre, p_dec),
                "per_token": {
                    "decode_vs_ref": dec_vs_ref_rows,
                    "prefill_vs_ref": pre_vs_ref_rows,
                    "prefill_plus_decode_vs_ref": pre_dec_vs_ref_rows,
                    "prefill_vs_decode": pre_vs_dec_rows,
                    "prefill_plus_decode_vs_decode": pre_dec_vs_dec_rows,
                },
            }
            if compare_data is not None:
                dec_key = f"p{p_idx}_dec"
                pre_key = f"p{p_idx}_pre"
                if dec_key in compare_data:
                    cmp_dec = compare_data[dec_key][:n_tok]
                    p_entry["decode_vs_compare_summary"] = compute_logit_parity_metrics(p_dec, cmp_dec)
                    p_entry["per_token"]["decode_vs_compare"] = _per_token_diff_rows(p_dec, cmp_dec)
                if pre_key in compare_data:
                    cmp_pre = compare_data[pre_key][:n_tok]
                    p_entry["prefill_vs_compare_summary"] = compute_logit_parity_metrics(p_full_pre, cmp_pre)
                    p_entry["per_token"]["prefill_vs_compare"] = _per_token_diff_rows(p_full_pre, cmp_pre)

            if trace_layers:
                num_layers = len(model.layers)
                layer_diffs: list[dict[str, Any]] = []
                for l_idx in range(num_layers):
                    d_in = np.concatenate(trace_buf["dec_mlp_in"][l_idx], axis=0)
                    p_in = np.concatenate(trace_buf["pre_mlp_in"][l_idx], axis=0)
                    d_mo = np.concatenate(trace_buf["dec_mlp_out"][l_idx], axis=0)
                    p_mo = np.concatenate(trace_buf["pre_mlp_out"][l_idx], axis=0)
                    d_lo = np.concatenate(trace_buf["dec_layer_out"][l_idx], axis=0)
                    p_lo = np.concatenate(trace_buf["pre_layer_out"][l_idx], axis=0)
                    pd_in_per_tok = [float(np.max(np.abs(p_in[t] - d_in[t]))) for t in range(n_tok)]
                    pd_mo_per_tok = [float(np.max(np.abs(p_mo[t] - d_mo[t]))) for t in range(n_tok)]
                    pd_lo_per_tok = [float(np.max(np.abs(p_lo[t] - d_lo[t]))) for t in range(n_tok)]
                    entry_l: dict[str, Any] = {
                        "layer": l_idx,
                        "pre_vs_dec_mlp_in_max": pd_in_per_tok,
                        "pre_vs_dec_mlp_out_max": pd_mo_per_tok,
                        "pre_vs_dec_layer_out_max": pd_lo_per_tok,
                    }
                    if compare_data is not None and f"p{p_idx}_l{l_idx}_dec_mlp_in" in compare_data:
                        c_di = compare_data[f"p{p_idx}_l{l_idx}_dec_mlp_in"]
                        c_do = compare_data[f"p{p_idx}_l{l_idx}_dec_mlp_out"]
                        c_dl = compare_data[f"p{p_idx}_l{l_idx}_dec_layer_out"]
                        entry_l["dec_vs_cmp_mlp_in_max"] = [
                            float(np.max(np.abs(d_in[t] - c_di[t]))) for t in range(n_tok)
                        ]
                        entry_l["dec_vs_cmp_mlp_out_max"] = [
                            float(np.max(np.abs(d_mo[t] - c_do[t]))) for t in range(n_tok)
                        ]
                        entry_l["dec_vs_cmp_layer_out_max"] = [
                            float(np.max(np.abs(d_lo[t] - c_dl[t]))) for t in range(n_tok)
                        ]
                    layer_diffs.append(entry_l)
                    if args.out_logits:
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_mlp_in"] = d_in.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_mlp_out"] = d_mo.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_layer_out"] = d_lo.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_attn_out"] = np.concatenate(
                            trace_buf["dec_attn_out"][l_idx], axis=0
                        ).astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_topk"] = np.concatenate(
                            trace_buf["dec_topk"][l_idx], axis=0
                        ).astype("<i4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_margin9"] = np.concatenate(
                            trace_buf["dec_margin9"][l_idx], axis=0
                        ).astype("<f4")
                        if trace_buf["dec_ple_out"].get(l_idx):
                            saved_arrays[f"p{p_idx}_l{l_idx}_dec_ple_out"] = np.concatenate(
                                trace_buf["dec_ple_out"][l_idx], axis=0
                            ).astype("<f4")
                            saved_arrays[f"p{p_idx}_l{l_idx}_dec_ple_emb"] = np.concatenate(
                                trace_buf["dec_ple_emb"][l_idx], axis=0
                            ).astype("<f4")
                p_entry["layer_trace"] = layer_diffs
                first_pd = next(
                    (
                        ld["layer"]
                        for ld in layer_diffs
                        if max(ld["pre_vs_dec_layer_out_max"]) > 0.05
                    ),
                    None,
                )
                _log_stage(f"tier2-diag p={p_idx} first layer pre_vs_dec > 0.05: {first_pd}")

            prompt_reports.append(p_entry)
            if args.out_logits:
                saved_arrays[f"p{p_idx}_dec"] = p_dec.astype("<f4")
                saved_arrays[f"p{p_idx}_pre_dec"] = p_pre_dec.astype("<f4")
                saved_arrays[f"p{p_idx}_pre"] = p_full_pre.astype("<f4")

        mem = _collect_memory_usage(engine.device)

    if args.out_logits:
        cast(Any, np.savez)(args.out_logits, **saved_arrays)

    report = {
        "diag_mode": args.diag_mode,
        "diag_dtype": getattr(args, "diag_dtype", "float32"),
        "use_triton": use_triton,
        "residency": residency,
        "prompts": prompt_reports,
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=mem["peak_vram_bytes"],
            peak_rss_bytes=mem["peak_rss_bytes"],
        ),
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log_stage(
        f"tier2-diag done peak_vram={report['memory_envelope']['peak_vram_mib']:.1f} MiB "
        f"peak_rss={report['memory_envelope']['peak_rss_mib']:.1f} MiB"
    )
    return 0


def _run_tier3_sequence(
    engine: Engine,
    d0_tokens: Sequence[int],
    d_long_prefix: Sequence[int],
    d_long_decode: Sequence[int],
    *,
    prefill_chunk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    import torch

    engine.reset()
    d0 = torch.stack([engine.decode_step(t) for t in d0_tokens], dim=0).float().cpu().numpy()

    engine.reset()
    last_pre = engine.prefill(d_long_prefix, chunk_size=prefill_chunk, return_last_only=True).float().cpu().numpy()
    d_long_dec = torch.stack([engine.decode_step(t) for t in d_long_decode], dim=0).float().cpu().numpy()
    d_long = np.concatenate([last_pre, d_long_dec], axis=0)

    engine.reset()
    d0_post_1 = torch.stack([engine.decode_step(t) for t in d0_tokens], dim=0).float().cpu().numpy()

    engine.reset()
    replay_tokens = d0_tokens[: min(4, len(d0_tokens))]
    d0_post_2 = torch.stack([engine.decode_step(t) for t in replay_tokens], dim=0).float().cpu().numpy()
    reset_replay_err = float(np.max(np.abs(d0_post_2 - d0_post_1[: len(replay_tokens)])))
    return d0, d_long, d0_post_1, d0_post_2, reset_replay_err


def _worker_tier3_ref(args: argparse.Namespace) -> int:
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf
    from qwen4_ssd.model import MoEBlock

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    decode_len = _env_int("QWEN4_BENCH_TIER3_DECODE_LEN", _env_int("QWEN4_BENCH_TG_LEN", 8))
    tier3_depth = int(args.tier3_depth)
    prompt_kind = str(getattr(args, "prompt_kind", "random"))
    use_triton_ref = not bool(getattr(args, "no_triton", False))
    out_topk_path = getattr(args, "out_topk", None)
    verified_token = _load_verified_stat_token(args)

    with (
        _with_reference(
            load_gguf,
            use_triton_ref,
            args.model,
            device=device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=args.max_context,
            residency=False,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(model, max_seq_len=args.max_context, kv_dtype=torch.float32, residency=False) as engine,
    ):
        d0_tokens, d_long_prefix, d_long_decode = _build_tier3_sequences(
            model.config.vocab_size,
            model.config.eos_token_id,
            tier3_depth=tier3_depth,
            decode_len=min(decode_len, max(1, args.max_context - tier3_depth)),
            prompt_kind=prompt_kind,
        )
        recorded_chunks: dict[int, list[np.ndarray]] = {i: [] for i in range(len(model.layers))}
        orig_routes: list[tuple[MoEBlock, Any]] = []
        if out_topk_path is not None:
            for l_idx, layer_mod in enumerate(model.layers):
                mlp = cast(MoEBlock, layer_mod.mlp)
                orig_r = mlp.route
                orig_routes.append((mlp, orig_r))

                def _record_route(
                    hidden_states: torch.Tensor,
                    *,
                    _orig: Any = orig_r,
                    _li: int = l_idx,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    tw, ti = _orig(hidden_states)
                    recorded_chunks[_li].append(ti.detach().to(torch.int32).cpu().numpy())
                    return tw, ti

                cast(Any, mlp).route = _record_route

        try:
            d0, d_long, d0_post, _, reset_err = _run_tier3_sequence(
                engine, d0_tokens, d_long_prefix, d_long_decode, prefill_chunk=prefill_chunk
            )
        finally:
            for mlp, orig_r in orig_routes:
                cast(Any, mlp).route = orig_r
        mem = _collect_memory_usage(engine.device)

    if out_topk_path is not None:
        layer_seqs = [np.concatenate(recorded_chunks[i], axis=0) for i in range(len(model.layers))]
        topk_arr = np.stack(layer_seqs, axis=1).astype("<i4", copy=False)
        cast(Any, np.save)(out_topk_path, topk_arr)

    combined = np.concatenate([d0, d_long, d0_post], axis=0).astype("<f4")
    Path(args.out_ref).write_bytes(combined.tobytes())
    meta = {
        "vocab_size": model.config.vocab_size,
        "prompt_kind": prompt_kind,
        "use_triton_ref": use_triton_ref,
        "d0_tokens": d0_tokens,
        "d_long_prefix": d_long_prefix,
        "d_long_decode": d_long_decode,
        "prefill_chunk": prefill_chunk,
        "d0_len": int(d0.shape[0]),
        "d_long_len": int(d_long.shape[0]),
        "d0_post_len": int(d0_post.shape[0]),
        "reset_replay_error": reset_err,
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=mem["peak_vram_bytes"], peak_rss_bytes=mem["peak_rss_bytes"]
        ),
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _worker_tier3_check(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf
    from qwen4_ssd.model import MoEBlock, _linear_dtype

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(Path(args.ref_meta).read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])
    d0_len = int(meta["d0_len"])
    d_long_len = int(meta["d_long_len"])
    d0_post_len = int(meta["d0_post_len"])
    total_rows = d0_len + d_long_len + d0_post_len

    ref_raw = Path(args.ref_logits).read_bytes()
    ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_rows, vocab_size)
    ref_d0 = ref_all[:d0_len]
    ref_d_long = ref_all[d0_len : d0_len + d_long_len]
    ref_d0_post = ref_all[d0_len + d_long_len :]

    ref_topk_path = getattr(args, "ref_topk", None)
    ref_topk = np.load(ref_topk_path) if ref_topk_path else None
    corrupt_slot = bool(getattr(args, "corrupt_cached_slot", False))

    prefetch = not args.no_prefetch
    verified_token = _load_verified_stat_token(args)
    disagreements: list[dict[str, Any]] = []
    total_layer_tokens = [0]
    corrupted_slot_info: dict[str, Any] | None = None

    with (
        _with_reference(
            load_gguf,
            True,
            args.model,
            device=device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=args.max_context,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            kv_dtype=torch.float32,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        orig_forwards: list[tuple[MoEBlock, Any]] = []
        if ref_topk is not None:
            _decode_eagerly(model)  # a recorded graph cannot take forced expert choices
            if ref_topk.shape[1] != model.config.num_hidden_layers:
                raise RuntimeError(
                    f"Tier 3 ref_topk layers mismatch: expected {model.config.num_hidden_layers}, "
                    f"got {ref_topk.shape[1]}."
                )
            cursors = [0 for _ in range(len(model.layers))]
            for l_idx, layer_mod in enumerate(model.layers):
                mlp = cast(MoEBlock, layer_mod.mlp)
                orig_fwd = mlp.forward
                orig_r = mlp.route
                orig_forwards.append((mlp, orig_fwd))

                def _replay_fwd(
                    hidden_states: torch.Tensor,
                    *,
                    residency: Any = None,
                    layer_idx: int | None = None,
                    _orig_fwd: Any = orig_fwd,
                    _orig: Any = orig_r,
                    _mlp: MoEBlock = mlp,
                    _li: int = l_idx,
                ) -> torch.Tensor:
                    assert ref_topk is not None
                    seq_len = int(hidden_states.shape[0])
                    start_tok = cursors[_li]
                    cursors[_li] = start_tok + seq_len
                    if start_tok + seq_len > int(ref_topk.shape[0]):
                        raise RuntimeError(
                            f"Tier 3 ref_topk exhausted at layer={_li}: "
                            f"{start_tok + seq_len} > {ref_topk.shape[0]}."
                        )
                    forced_np = ref_topk[start_tok : start_tok + seq_len, _li, :]
                    forced_idx = torch.from_numpy(forced_np.copy()).to(
                        device=hidden_states.device, dtype=torch.long
                    )

                    _, our_ti = _orig(hidden_states)
                    rlogits = _mlp.gate(hidden_states.to(_linear_dtype(_mlp.gate, hidden_states.dtype)))
                    rprobs = F.softmax(rlogits, dim=-1, dtype=torch.float32)

                    probs_cpu = rprobs.detach().cpu().numpy()
                    logits_cpu = rlogits.detach().float().cpu().numpy()
                    our_cpu = our_ti.detach().cpu().numpy()
                    for row in range(seq_len):
                        s_our = set(int(x) for x in our_cpu[row].tolist())
                        s_ref = set(int(x) for x in forced_np[row].tolist())
                        if s_our != s_ref:
                            only_our = sorted(s_our - s_ref)
                            only_ref = sorted(s_ref - s_our)
                            p_our_max = max(float(probs_cpu[row, e]) for e in only_our)
                            p_ref_min = min(float(probs_cpu[row, e]) for e in only_ref)
                            z_our_max = max(float(logits_cpu[row, e]) for e in only_our)
                            z_ref_min = min(float(logits_cpu[row, e]) for e in only_ref)
                            ranks = np.argsort(-probs_cpu[row])
                            rank_map = {int(e): r for r, e in enumerate(ranks.tolist())}
                            disagreements.append(
                                {
                                    "mode": "tier3_sequence",
                                    "prompt_index": 0,
                                    "pos": start_tok + row,
                                    "layer": _li,
                                    "n_diff": len(only_our),
                                    "prob_gap": p_our_max - p_ref_min,
                                    "logit_gap": z_our_max - z_ref_min,
                                    "max_llama_rank": max(rank_map[e] for e in only_ref),
                                }
                            )
                    total_layer_tokens[0] += seq_len

                    forced_weights = torch.gather(rprobs, -1, forced_idx)
                    if _mlp.norm_topk_prob:
                        forced_weights = forced_weights / forced_weights.sum(dim=-1, keepdim=True)
                    forced_weights_dt = forced_weights.to(rlogits.dtype)

                    def _forced_route(_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        return forced_weights_dt, forced_idx

                    cast(Any, _mlp).route = _forced_route
                    try:
                        return cast(
                            torch.Tensor, _orig_fwd(hidden_states, residency=residency, layer_idx=layer_idx)
                        )
                    finally:
                        cast(Any, _mlp).route = _orig

                cast(Any, mlp).forward = _replay_fwd

        patched_methods: list[tuple[str, Any]] = []
        res_mgr = engine.residency
        if corrupt_slot and res_mgr is not None:
            did_corrupt = [False]

            def _corrupt_one_hit(layer_idx: int, expert_ids: Sequence[int]) -> None:
                nonlocal corrupted_slot_info
                assert res_mgr is not None
                for eid in expert_ids:
                    slot_id = res_mgr._vram_pool.slots.get((layer_idx, int(eid)))
                    if slot_id is not None:
                        # Flip quantized payload nibbles in the first gate blocks of an active slot (keeps FP16
                        # scales finite). The gate matrix starts head_offset bytes into the slot.
                        head = res_mgr.head_offsets[layer_idx]
                        res_mgr.vram_bank[slot_id, head + 2 : head + 18] ^= 0x55
                        res_mgr.vram_bank[slot_id, head + 20 : head + 36] ^= 0x55
                        did_corrupt[0] = True
                        corrupted_slot_info = {
                            "layer_idx": int(layer_idx),
                            "expert_id": int(eid),
                            "vram_slot_id": int(slot_id),
                        }
                        return

            orig_resolve = res_mgr.resolve_decode
            orig_prefill = res_mgr.execute_prefill

            # Decoding picks slots in resolve_decode (graphs), or runs a one-token execute_prefill (the eager oracle).
            def _corrupting_resolve(layer_idx: int, expert_ids: Sequence[int]) -> list[int]:
                if not did_corrupt[0]:
                    _corrupt_one_hit(layer_idx, expert_ids)
                return orig_resolve(layer_idx, expert_ids)

            def _corrupting_prefill(
                layer_idx: int, hidden_states: torch.Tensor, top_k_index: torch.Tensor, *rest: Any
            ) -> Any:
                if not did_corrupt[0] and hidden_states.shape[0] == 1:
                    _corrupt_one_hit(layer_idx, top_k_index[0].tolist())
                return orig_prefill(layer_idx, hidden_states, top_k_index, *rest)

            patched_methods = [("resolve_decode", orig_resolve), ("execute_prefill", orig_prefill)]
            cast(Any, res_mgr).resolve_decode = _corrupting_resolve
            cast(Any, res_mgr).execute_prefill = _corrupting_prefill

        try:
            d0, d_long, d0_post, _, reset_err = _run_tier3_sequence(
                engine,
                meta["d0_tokens"],
                meta["d_long_prefix"],
                meta["d_long_decode"],
                prefill_chunk=int(meta["prefill_chunk"]),
            )
        finally:
            for mlp, orig_fwd in orig_forwards:
                cast(Any, mlp).forward = orig_fwd
            for name, original in patched_methods:
                setattr(res_mgr, name, original)

        if corrupt_slot and corrupted_slot_info is None:
            raise RuntimeError("Negative control --corrupt-cached-slot never observed an active VRAM cache hit.")
        mem = _collect_memory_usage(engine.device)

    actual_all = np.concatenate([d0, d_long, d0_post], axis=0)
    gate = evaluate_tier3_gate(
        compute_logit_parity_metrics(actual_all, ref_all),
        peak_vram_bytes=mem["peak_vram_bytes"],
        peak_rss_bytes=mem["peak_rss_bytes"],
        reset_replay_error=reset_err,
    )
    if ref_topk is not None:
        gate["replay_mode"] = "same_expert_ids"
        router_check = evaluate_tier2_router_check(
            disagreements,
            total_layer_tokens=total_layer_tokens[0],
        )
        gate["router_check"] = router_check
        if not router_check["passed"]:
            gate["passed"] = False
            for msg in router_check["failures"]:
                gate["failures"].append(f"[router] {msg}")
    if corrupted_slot_info is not None:
        gate["corrupted_slot"] = corrupted_slot_info

    gate["variant"] = f"{args.cache_policy}_prefetch_{'on' if prefetch else 'off'}"
    gate["cache_policy"] = args.cache_policy
    gate["prefetch"] = prefetch
    gate["prompt_kind"] = meta.get("prompt_kind", "random")
    gate["use_triton_ref"] = meta.get("use_triton_ref", True)
    gate["depth_0"] = compute_logit_parity_metrics(d0, ref_d0)
    gate["depth_long"] = compute_logit_parity_metrics(d_long, ref_d_long)
    gate["post_reset"] = compute_logit_parity_metrics(d0_post, ref_d0_post)

    Path(args.out_json).write_text(json.dumps(gate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if gate["passed"] else 1


def _worker_bench_qwen4(args: argparse.Namespace) -> int:
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    tg_len = _env_int("QWEN4_BENCH_TG_LEN", 128)
    pp_len = _env_int("QWEN4_BENCH_PP_LEN", 512)
    depth_len = _env_int("QWEN4_BENCH_DEPTH", 4096)
    reps = int(args.reps)
    prefetch = not args.no_prefetch

    def _sync_cuda() -> None:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    verified_token = _load_verified_stat_token(args)
    results: dict[str, Any] = {}
    with (
        _with_reference(
            load_gguf,
            True,
            args.model,
            device=device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=args.max_context,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            kv_dtype=torch.float32,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        gen = torch.Generator(device="cpu").manual_seed(20261208)
        tg_tokens = [int(t) for t in torch.randint(0, vocab_size, (tg_len,), generator=gen).tolist()]
        pp_tokens = [int(t) for t in torch.randint(0, vocab_size, (pp_len,), generator=gen).tolist()]
        depth_tokens = [int(t) for t in torch.randint(0, vocab_size, (depth_len,), generator=gen).tolist()]

        def _measure_sample(tokens: int, fn: Any) -> dict[str, Any]:
            _sync_cuda()
            t0 = time.perf_counter()
            fn()
            _sync_cuda()
            elapsed = time.perf_counter() - t0
            st = engine.stats()
            mem = _collect_memory_usage(engine.device)
            return telemetry_from_engine_stats(
                st,
                tokens=tokens,
                elapsed_seconds=elapsed,
                vram_free_bytes=mem["vram_free_bytes"],
                vram_total_bytes=mem["vram_total_bytes"],
                proc_hwm_bytes=mem["peak_rss_bytes"],
            )

        if args.mode == "cold":
            engine.reset()
            sample = _measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens])
            results["cold_tg128_d0"] = aggregate_telemetry_samples([sample])
            if args.include_depth_cells and depth_len + tg_len <= args.max_context:
                # Reach the depth, then empty the expert pools so the timed tokens start cold there too.
                engine.reset()
                engine.prefill(depth_tokens, chunk_size=prefill_chunk, return_last_only=True)
                _sync_cuda()
                snap = _snapshot_state_cpu(engine.state)
                if engine.residency is not None:
                    engine.residency.clear_cache()
                _reset_sequence_preserving_cache(engine, snap)
                sample = _measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens])
                results["cold_tg128_d4096"] = aggregate_telemetry_samples([sample])
        else:
            # Warm cache before timed repetitions without resetting residency pools.
            engine.reset()
            engine.prefill(pp_tokens[: min(len(pp_tokens), 64)], chunk_size=prefill_chunk, return_last_only=True)
            for tok in tg_tokens[: min(len(tg_tokens), 16)]:
                engine.decode_step(tok)
            _sync_cuda()

            warm_d0_samples: list[dict[str, Any]] = []
            for _ in range(reps):
                engine.reset()
                warm_d0_samples.append(_measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens]))
            results["warm_tg128_d0"] = aggregate_telemetry_samples(warm_d0_samples)

            if args.include_depth_cells and depth_len + tg_len <= args.max_context:
                engine.reset()
                engine.prefill(depth_tokens, chunk_size=prefill_chunk, return_last_only=True)
                _sync_cuda()
                snap = _snapshot_state_cpu(engine.state)
                # 1-token warmup at target depth outside timed loop
                engine.decode_step(tg_tokens[0])
                _sync_cuda()

                warm_d4096_samples: list[dict[str, Any]] = []
                for _ in range(reps):
                    _reset_sequence_preserving_cache(engine, snap)
                    warm_d4096_samples.append(
                        _measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens])
                    )
                results["warm_tg128_d4096"] = aggregate_telemetry_samples(warm_d4096_samples)

            pp_samples: list[dict[str, Any]] = []
            for _ in range(reps):
                engine.reset()
                pp_samples.append(
                    _measure_sample(
                        pp_len,
                        lambda: engine.prefill(pp_tokens, chunk_size=prefill_chunk, return_last_only=True),
                    )
                )
            results["pp512_d0"] = aggregate_telemetry_samples(pp_samples)

    Path(args.out_json).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _run_python_worker(
    worker_args: Sequence[str],
    *,
    capture_output: bool = True,
    verified_receipt: tuple[Path, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = repo_root if not existing_pp else f"{repo_root}{os.pathsep}{existing_pp}"
    if verified_receipt is not None:
        env["QWEN4_BENCH_VERIFIED_NONCE"] = verified_receipt[1]
    cmd = [sys.executable, "-m", "bench.benchmark", *worker_args]
    return subprocess.run(cmd, env=env, capture_output=capture_output, text=True, check=False)


def _run_llama_logits(
    llama_logits_bin: Path,
    llama_paths: LlamaCppPaths,
    model_path: Path,
    prompts: Sequence[Mapping[str, Any]],
    work_dir: Path,
    *,
    tag: str = "tier2",
    capture_topk: bool = True,
) -> tuple[Path, dict[str, Any]]:
    tokens_txt = work_dir / f"{tag}_tokens.txt"
    tokens_txt.write_text(
        "\n".join(" ".join(str(int(t)) for t in p["tokens"]) for p in prompts) + "\n",
        encoding="utf-8",
    )
    ref_logits = work_dir / f"{tag}_ref_logits.f32"
    ref_topk = work_dir / f"{tag}_ref_topk.q4tk"
    cmd = [str(llama_logits_bin), str(model_path), str(tokens_txt), str(ref_logits)]
    if capture_topk:
        cmd.extend(["--topk-out", str(ref_topk)])

    t0 = time.monotonic()
    env = llama_subprocess_env(llama_paths.bin_dir)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stdout_text, stderr_text = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-logits failed (rc={proc.returncode}): {(stderr_text or stdout_text).strip()[-1000:]}"
        )
    info: dict[str, Any] = {
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "tokens_txt": str(tokens_txt),
    }
    if ref_topk.is_file():
        info["topk_path"] = str(ref_topk)
    return ref_logits, info


def _run_llama_cpu_control(
    llama_logits_bin: Path,
    llama_paths: LlamaCppPaths,
    model_path: Path,
    tokens_txt: Path,
    work_dir: Path,
    *,
    tag: str = "tier2",
) -> Path | None:
    cpu_logits = work_dir / f"{tag}_cpu_logits.f32"
    env = llama_subprocess_env(llama_paths.bin_dir)
    env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        proc = subprocess.run(
            [str(llama_logits_bin), str(model_path), str(tokens_txt), str(cpu_logits), "--cpu"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0 or not cpu_logits.is_file():
        return None
    return cpu_logits


def _run_tier2_worker(
    *,
    model_path: Path,
    prompts: Sequence[Mapping[str, Any]],
    ref_logits: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
    ref_topk: Path | None = None,
    cpu_logits: Path | None = None,
    tag: str = "tier2",
) -> dict[str, Any]:
    prompts_json = work_dir / f"{tag}_prompts.json"
    prompts_json.write_text(json.dumps(list(prompts), indent=2), encoding="utf-8")
    save_dir = work_dir / f"{tag}_logits_cache"
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_json = save_dir / f"{tag}_raw.json"
    out_json = work_dir / ("tier2-parity.json" if tag == "tier2" else f"tier2-{tag}.json")
    w_args = [
        "--worker",
        "tier2",
        "--model",
        str(model_path),
        "--prompts-json",
        str(prompts_json),
        "--ref-logits",
        str(ref_logits),
        "--max-context",
        str(max_context),
        "--save-dir",
        str(save_dir),
        "--raw-out-json",
        str(raw_json),
        "--raw-only",
        "--out-json",
        str(out_json),
    ]
    if ref_topk is not None:
        w_args.extend(["--ref-topk", str(ref_topk)])
    if cpu_logits is not None:
        w_args.extend(["--cpu-logits", str(cpu_logits)])
    _append_common_worker_args(
        w_args,
        device=device,
        vram_cache_mb=vram_cache_mb,
        ram_cache_mb=ram_cache_mb,
        no_verify=no_verify,
        sha256=sha256,
        verified_receipt=verified_receipt,
    )

    res = _run_python_worker(w_args, verified_receipt=verified_receipt)
    if res.returncode != 0 or not raw_json.is_file():
        raise RuntimeError(f"Tier 2 worker failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-1000:]}")

    score_res = _run_python_worker(
        ["--worker", "tier2-score", "--raw-json", str(raw_json), "--out-json", str(out_json)]
    )
    if out_json.is_file():
        data: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
        shutil.rmtree(save_dir, ignore_errors=True)
        return data
    raise RuntimeError(
        f"Tier 2 scoring worker failed (rc={score_res.returncode}): "
        f"{(score_res.stderr or score_res.stdout).strip()[-1000:]}"
    )


def _merge_tier2_subreports(original: Mapping[str, Any], heldout: Mapping[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    for label, sub in (("original", original), ("heldout", heldout)):
        if not sub.get("passed", False):
            for msg in sub.get("failures", []):
                failures.append(f"[{label}] {msg}")

    om = original.get("metrics", {})
    hm = heldout.get("metrics", {})
    min_cos_vals = [float(x["min_cosine_similarity"]) for x in (om, hm) if x.get("min_cosine_similarity") is not None]
    mean_cos_vals = [
        float(x["mean_cosine_similarity"]) for x in (om, hm) if x.get("mean_cosine_similarity") is not None
    ]
    max_abs_vals = [float(x["max_abs_error"]) for x in (om, hm) if x.get("max_abs_error") is not None]
    non_tie_vals = [
        float(x["non_tie_top1_agreement"]) for x in (om, hm) if x.get("non_tie_top1_agreement") is not None
    ]
    tie_top5_vals = [float(x["tie_top5_agreement"]) for x in (om, hm) if x.get("tie_top5_agreement") is not None]
    top1_vals = [float(x["top1_agreement"]) for x in (om, hm) if x.get("top1_agreement") is not None]

    merged: dict[str, Any] = {
        "passed": bool(original.get("passed", False)) and bool(heldout.get("passed", False)),
        "failures": failures,
        "thresholds": original.get("thresholds", {}),
        "metrics": {
            "all_finite": bool(om.get("all_finite", False)) and bool(hm.get("all_finite", False)),
            "n_tokens": int(om.get("n_tokens", 0)) + int(hm.get("n_tokens", 0)),
            "vocab_size": om.get("vocab_size") or hm.get("vocab_size"),
            "min_cosine_similarity": min(min_cos_vals) if min_cos_vals else None,
            "mean_cosine_similarity": mean(mean_cos_vals) if mean_cos_vals else None,
            "top1_agreement": min(top1_vals) if top1_vals else None,
            "non_tie_top1_agreement": min(non_tie_vals) if non_tie_vals else None,
            "tie_top5_agreement": min(tie_top5_vals) if tie_top5_vals else None,
            "max_abs_error": max(max_abs_vals) if max_abs_vals else None,
        },
        "original": dict(original),
        "heldout": dict(heldout),
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=max(
                int(original.get("memory_envelope", {}).get("peak_vram_bytes", 0)),
                int(heldout.get("memory_envelope", {}).get("peak_vram_bytes", 0)),
            ),
            peak_rss_bytes=max(
                int(original.get("memory_envelope", {}).get("peak_rss_bytes", 0)),
                int(heldout.get("memory_envelope", {}).get("peak_rss_bytes", 0)),
            ),
        ),
    }

    orc = original.get("router_check")
    hrc = heldout.get("router_check")
    if isinstance(orc, Mapping) and isinstance(hrc, Mapping):
        tot_lt = int(orc.get("total_layer_tokens", 0)) + int(hrc.get("total_layer_tokens", 0))
        d_cnt = int(orc.get("disagreement_count", 0)) + int(hrc.get("disagreement_count", 0))
        prob_obs = [
            float(x["max_prob_gap_observed"])
            for x in (orc, hrc)
            if x.get("max_prob_gap_observed") is not None
        ]
        logit_obs = [
            float(x["max_logit_gap_observed"])
            for x in (orc, hrc)
            if x.get("max_logit_gap_observed") is not None
        ]
        merged["router_check"] = {
            "passed": bool(orc.get("passed", False)) and bool(hrc.get("passed", False)),
            "failures": [*orc.get("failures", []), *hrc.get("failures", [])],
            "max_prob_gap_threshold": orc.get("max_prob_gap_threshold"),
            "max_logit_gap_threshold": orc.get("max_logit_gap_threshold"),
            "total_layer_tokens": tot_lt,
            "disagreement_count": d_cnt,
            "disagreement_rate": float(d_cnt / tot_lt) if tot_lt > 0 else 0.0,
            "max_prob_gap_observed": max(prob_obs) if prob_obs else None,
            "max_logit_gap_observed": max(logit_obs) if logit_obs else None,
            "original": dict(orc),
            "heldout": dict(hrc),
        }

    ofree = (
        original.get("free_running", {}).get("metrics")
        if isinstance(original.get("free_running"), Mapping)
        else None
    )
    hfree = (
        heldout.get("free_running", {}).get("metrics")
        if isinstance(heldout.get("free_running"), Mapping)
        else None
    )
    if isinstance(ofree, Mapping) and isinstance(hfree, Mapping):
        f_min_cos = [
            float(x["min_cosine_similarity"]) for x in (ofree, hfree) if x.get("min_cosine_similarity") is not None
        ]
        f_non_tie = [
            float(x["non_tie_top1_agreement"]) for x in (ofree, hfree) if x.get("non_tie_top1_agreement") is not None
        ]
        f_max_abs = [float(x["max_abs_error"]) for x in (ofree, hfree) if x.get("max_abs_error") is not None]
        merged["free_running"] = {
            "metrics": {
                "min_cosine_similarity": min(f_min_cos) if f_min_cos else None,
                "non_tie_top1_agreement": min(f_non_tie) if f_non_tie else None,
                "max_abs_error": max(f_max_abs) if f_max_abs else None,
            },
            "original": dict(original["free_running"]),
            "heldout": dict(heldout["free_running"]),
        }

    ocpu = original.get("llama_cpu_vs_cuda")
    hcpu = heldout.get("llama_cpu_vs_cuda")
    if (
        isinstance(ocpu, Mapping)
        and ocpu.get("status") == "ok"
        and isinstance(hcpu, Mapping)
        and hcpu.get("status") == "ok"
    ):
        omc = ocpu["metrics"]
        hmc = hcpu["metrics"]
        merged["llama_cpu_vs_cuda"] = {
            "status": "ok",
            "metrics": {
                "min_cosine_similarity": min(
                    float(omc["min_cosine_similarity"]), float(hmc["min_cosine_similarity"])
                ),
                "non_tie_top1_agreement": min(
                    float(omc["non_tie_top1_agreement"]), float(hmc["non_tie_top1_agreement"])
                ),
                "max_abs_error": max(float(omc["max_abs_error"]), float(hmc["max_abs_error"])),
            },
            "original": dict(ocpu),
            "heldout": dict(hcpu),
        }
    elif isinstance(ocpu, Mapping):
        merged["llama_cpu_vs_cuda"] = dict(ocpu)

    return merged


def _run_tier3_suite(
    *,
    model_path: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    tier3_depth: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    all_variants = (("lfu", True), ("lfu", False), ("lru", True), ("lru", False))

    def _run_tier3_pass(
        *,
        tag: str,
        prompt_kind: str,
        use_triton_ref: bool,
        capture_topk: bool,
        variants: Sequence[tuple[str, bool]],
    ) -> dict[str, Any]:
        ref_logits = work_dir / f"tier3_{tag}_ref.f32"
        ref_meta = work_dir / f"tier3_{tag}_meta.json"
        ref_topk = work_dir / f"tier3_{tag}_topk.npy"
        ref_args = [
            "--worker",
            "tier3-ref",
            "--model",
            str(model_path),
            "--max-context",
            str(max_context),
            "--tier3-depth",
            str(tier3_depth),
            "--prompt-kind",
            prompt_kind,
            "--out-ref",
            str(ref_logits),
            "--out-json",
            str(ref_meta),
        ]
        if not use_triton_ref:
            ref_args.append("--no-triton")
        if capture_topk:
            ref_args.extend(["--out-topk", str(ref_topk)])
        _append_common_worker_args(
            ref_args,
            device=device,
            vram_cache_mb=None,
            ram_cache_mb=None,
            no_verify=no_verify,
            sha256=sha256,
            verified_receipt=verified_receipt,
        )
        t_ref0 = time.perf_counter()
        _log_stage(
            f"running Tier 3 uncached eager reference ({tag}, depth={tier3_depth}, use_triton={use_triton_ref})..."
        )
        ref_res = _run_python_worker(ref_args, verified_receipt=verified_receipt)
        if ref_res.returncode != 0 or not ref_logits.is_file() or not ref_meta.is_file():
            raise RuntimeError(
                f"Tier 3 eager reference worker ({tag}) failed (rc={ref_res.returncode}): "
                f"{(ref_res.stderr or ref_res.stdout).strip()[-1000:]}"
            )
        _log_stage(f"Tier 3 reference ({tag}) finished in {time.perf_counter() - t_ref0:.1f}s")

        variant_results: dict[str, dict[str, Any]] = {}
        pass_ok = True
        pass_failures: list[str] = []
        worst_abs = 0.0
        worst_reset = 0.0
        min_top1 = 1.0
        peak_vram = 0
        peak_rss = 0

        for policy, prefetch in variants:
            vname = f"{policy}_prefetch_{'on' if prefetch else 'off'}"
            out_json = work_dir / f"tier3-{tag}-{vname}.json"
            chk_args = [
                "--worker",
                "tier3-check",
                "--model",
                str(model_path),
                "--ref-logits",
                str(ref_logits),
                "--ref-meta",
                str(ref_meta),
                "--max-context",
                str(max_context),
                "--cache-policy",
                policy,
                "--out-json",
                str(out_json),
            ]
            if capture_topk:
                chk_args.extend(["--ref-topk", str(ref_topk)])
            if not prefetch:
                chk_args.append("--no-prefetch")
            _append_common_worker_args(
                chk_args,
                device=device,
                vram_cache_mb=vram_cache_mb,
                ram_cache_mb=ram_cache_mb,
                no_verify=no_verify,
                sha256=sha256,
                verified_receipt=verified_receipt,
            )

            t_chk0 = time.perf_counter()
            _log_stage(f"running Tier 3 parity check: {tag}/{vname}...")
            chk_res = _run_python_worker(chk_args, verified_receipt=verified_receipt)
            _log_stage(
                f"Tier 3 check {tag}/{vname} finished in {time.perf_counter() - t_chk0:.1f}s (rc={chk_res.returncode})"
            )
            if not out_json.is_file():
                raise RuntimeError(
                    f"Tier 3 check worker {tag}/{vname} crashed (rc={chk_res.returncode}): "
                    f"{(chk_res.stderr or chk_res.stdout).strip()[-1000:]}"
                )
            vdata = json.loads(out_json.read_text(encoding="utf-8"))
            variant_results[vname] = vdata
            if not vdata.get("passed", False):
                pass_ok = False
                for fmsg in vdata.get("failures", []):
                    pass_failures.append(f"[{vname}] {fmsg}")
            vm = vdata.get("metrics", {})
            if vm.get("max_abs_error") is not None:
                worst_abs = max(worst_abs, float(vm["max_abs_error"]))
            if vm.get("top1_agreement") is not None:
                min_top1 = min(min_top1, float(vm["top1_agreement"]))
            if vdata.get("reset_replay_error") is not None:
                worst_reset = max(worst_reset, float(vdata["reset_replay_error"]))
            venv = vdata.get("memory_envelope", {})
            peak_vram = max(peak_vram, int(venv.get("peak_vram_bytes", 0)))
            peak_rss = max(peak_rss, int(venv.get("peak_rss_bytes", 0)))

        for tmp_f in (ref_logits, ref_topk):
            if tmp_f.is_file():
                tmp_f.unlink()

        return {
            "passed": pass_ok,
            "failures": pass_failures,
            "metrics": {
                "all_finite": all(v.get("metrics", {}).get("all_finite", False) for v in variant_results.values()),
                "top1_agreement": min_top1,
                "max_abs_error": worst_abs,
            },
            "reset_replay_error": worst_reset,
            "memory_envelope": check_memory_envelope(peak_vram_bytes=peak_vram, peak_rss_bytes=peak_rss),
            "variants": variant_results,
        }

    rand_suite = _run_tier3_pass(
        tag="random",
        prompt_kind="random",
        use_triton_ref=True,
        capture_topk=False,
        variants=all_variants,
    )
    real_suite = _run_tier3_pass(
        tag="realtext",
        prompt_kind="real_text",
        use_triton_ref=True,
        capture_topk=False,
        variants=all_variants,
    )
    pt_suite = _run_tier3_pass(
        tag="pytorch_triton_replay",
        prompt_kind="random",
        use_triton_ref=False,
        capture_topk=True,
        variants=(("lfu", True),),
    )
    pt_check = pt_suite["variants"]["lfu_prefetch_on"]

    failures = list(rand_suite["failures"])
    for fmsg in real_suite["failures"]:
        failures.append(f"[real_text] {fmsg}")
    for fmsg in pt_suite["failures"]:
        failures.append(f"[pytorch_triton_replay] {fmsg}")

    peak_vram = max(
        int(rand_suite["memory_envelope"]["peak_vram_bytes"]),
        int(real_suite["memory_envelope"]["peak_vram_bytes"]),
        int(pt_suite["memory_envelope"]["peak_vram_bytes"]),
    )
    peak_rss = max(
        int(rand_suite["memory_envelope"]["peak_rss_bytes"]),
        int(real_suite["memory_envelope"]["peak_rss_bytes"]),
        int(pt_suite["memory_envelope"]["peak_rss_bytes"]),
    )
    return {
        "passed": bool(rand_suite["passed"]) and bool(real_suite["passed"]) and bool(pt_suite["passed"]),
        "failures": failures,
        "metrics": {
            "all_finite": bool(
                rand_suite["metrics"]["all_finite"]
                and real_suite["metrics"]["all_finite"]
                and pt_suite["metrics"]["all_finite"]
            ),
            "top1_agreement": min(
                float(rand_suite["metrics"]["top1_agreement"]),
                float(real_suite["metrics"]["top1_agreement"]),
                float(pt_suite["metrics"]["top1_agreement"]),
            ),
            "max_abs_error": max(
                float(rand_suite["metrics"]["max_abs_error"]),
                float(real_suite["metrics"]["max_abs_error"]),
                float(pt_suite["metrics"]["max_abs_error"]),
            ),
        },
        "reset_replay_error": max(
            float(rand_suite["reset_replay_error"]),
            float(real_suite["reset_replay_error"]),
            float(pt_suite["reset_replay_error"]),
        ),
        "memory_envelope": check_memory_envelope(peak_vram_bytes=peak_vram, peak_rss_bytes=peak_rss),
        "variants": rand_suite["variants"],
        "real_text": real_suite,
        "pytorch_triton_replay": pt_check,
    }


def _run_qwen4_timed_suite(
    *,
    model_path: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    reps: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    def _invoke(tag: str, *, mode: str, policy: str, prefetch: bool, include_depth: bool) -> dict[str, Any]:
        out_json = work_dir / f"qwen4-{tag}.json"
        w_args = [
            "--worker",
            "bench-qwen4",
            "--model",
            str(model_path),
            "--mode",
            mode,
            "--cache-policy",
            policy,
            "--max-context",
            str(max_context),
            "--reps",
            str(reps),
            "--out-json",
            str(out_json),
        ]
        if not prefetch:
            w_args.append("--no-prefetch")
        if include_depth:
            w_args.append("--include-depth-cells")
        _append_common_worker_args(
            w_args,
            device=device,
            vram_cache_mb=vram_cache_mb,
            ram_cache_mb=ram_cache_mb,
            no_verify=no_verify,
            sha256=sha256,
            verified_receipt=verified_receipt,
        )

        t_w0 = time.perf_counter()
        _log_stage(f"running timed suite cell: {tag}...")
        res = _run_python_worker(w_args, verified_receipt=verified_receipt)
        _log_stage(f"timed cell {tag} finished in {time.perf_counter() - t_w0:.1f}s")
        if res.returncode != 0 or not out_json.is_file():
            raise RuntimeError(
                f"qwen4-ssd benchmark worker {tag} failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()[-1000:]}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))

    cold = _invoke("cold", mode="cold", policy="lfu", prefetch=True, include_depth=True)
    warm_primary = _invoke("lfu-prefetch-on", mode="warm", policy="lfu", prefetch=True, include_depth=True)
    cells = {**cold, **warm_primary}

    ablations: dict[str, Any] = {
        "lfu_prefetch_on": warm_primary,
        "lfu_prefetch_off": _invoke("lfu-prefetch-off", mode="warm", policy="lfu", prefetch=False, include_depth=False),
        "lru_prefetch_on": _invoke("lru-prefetch-on", mode="warm", policy="lru", prefetch=True, include_depth=False),
        "lru_prefetch_off": _invoke("lru-prefetch-off", mode="warm", policy="lru", prefetch=False, include_depth=False),
    }
    return cells, ablations


def run_benchmark(
    *,
    model: str | Path | None = None,
    parity_only: bool = False,
    out_dir: str | Path | None = None,
    reps: int = 3,
    max_context: int = 4608,
    tier3_depth: int = 2048,
    vram_cache_mb: float | None = None,
    ram_cache_mb: float | None = None,
    llama_cpp_dir: str | Path | None = None,
    no_verify: bool = False,
    sha256: str | None = None,
    device: str | None = None,
    run_baselines: bool = True,
) -> dict[str, Any]:
    """Run Parity-gated local Tier 2/Tier 3 checks and (unless ``parity_only``) cold/warm benchmarks."""
    if reps < 1:
        raise ValueError(f"--reps must be >= 1, got {reps}.")
    if max_context <= 0:
        raise ValueError(f"--max-context must be positive, got {max_context}.")
    if tier3_depth <= 0:
        raise ValueError(f"--tier3-depth must be positive, got {tier3_depth}.")

    ac_at_start = ac_power_online()
    if ac_at_start is False and not parity_only:
        _log_stage("WARNING: running on battery; timed results will understate this machine's speed.")
    t_v0 = time.perf_counter()
    _log_stage("verifying GGUF and locating local CUDA llama.cpp...")
    resolved_model = resolve_gguf_path(model, expected_sha256=sha256, verify=not no_verify)
    _log_stage(f"GGUF verified in {time.perf_counter() - t_v0:.1f}s: {resolved_model}")
    llama_paths = find_llama_cpp_paths(llama_cpp_dir, build_if_missing=True)
    llama_logits_bin = compile_llama_logits(llama_paths)

    persistent_out = Path(out_dir).expanduser().resolve() if out_dir is not None else None
    if persistent_out is not None:
        persistent_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="qwen4_ssd_bench_") as tmp_dir:
        work_dir = persistent_out if persistent_out is not None else Path(tmp_dir)
        effective_tier3_depth = _env_int("QWEN4_BENCH_TIER3_DEPTH", tier3_depth)
        verified_receipt = None if no_verify else _create_verified_receipt(resolved_model, work_dir, sha256=sha256)

        try:
            # 1. Sequential Tier 2 reference logits (traced CUDA llama-logits) -> isolated Tier 2 replay + score
            def _eval_tier2_set(tag: str, prompts: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], float]:
                t_l0 = time.perf_counter()
                _log_stage(f"running Tier 2 llama-logits reference ({tag})...")
                ref_logits, logits_info = _run_llama_logits(
                    llama_logits_bin, llama_paths, resolved_model, prompts, work_dir, tag=tag
                )
                elapsed = float(logits_info.get("elapsed_seconds", round(time.perf_counter() - t_l0, 3)))
                _log_stage(f"llama-logits ({tag}) finished in {time.perf_counter() - t_l0:.1f}s")

                tokens_txt_raw = logits_info.get("tokens_txt")
                cpu_logits = (
                    _run_llama_cpu_control(
                        llama_logits_bin,
                        llama_paths,
                        resolved_model,
                        Path(tokens_txt_raw),
                        work_dir,
                        tag=tag,
                    )
                    if tokens_txt_raw is not None
                    else None
                )
                ref_topk = Path(logits_info["topk_path"]) if "topk_path" in logits_info else None
                t_t2 = time.perf_counter()
                _log_stage(f"running Tier 2 qwen4_ssd parity worker ({tag})...")
                res = _run_tier2_worker(
                    model_path=resolved_model,
                    prompts=prompts,
                    ref_logits=ref_logits,
                    work_dir=work_dir,
                    device=device,
                    max_context=max_context,
                    vram_cache_mb=vram_cache_mb,
                    ram_cache_mb=ram_cache_mb,
                    no_verify=no_verify,
                    sha256=sha256,
                    verified_receipt=verified_receipt,
                    ref_topk=ref_topk,
                    cpu_logits=cpu_logits,
                    tag=tag,
                )
                _log_stage(f"Tier 2 worker ({tag}) finished in {time.perf_counter() - t_t2:.1f}s")
                for tmp_f in (ref_logits, ref_topk, cpu_logits):
                    if tmp_f is not None and tmp_f.is_file():
                        tmp_f.unlink()
                return res, elapsed

            tier2_orig, orig_logits_s = _eval_tier2_set("original", TIER2_PROMPTS)
            logits_elapsed_s = orig_logits_s
            if not tier2_orig.get("passed", False):
                if persistent_out is not None:
                    (persistent_out / "tier2-parity.json").write_text(
                        json.dumps(tier2_orig, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                raise ParityGateError(f"Tier 2 Parity gate failed: {tier2_orig.get('failures')}")

            if TIER2_HELDOUT_PROMPTS:
                tier2_held, held_logits_s = _eval_tier2_set("heldout", TIER2_HELDOUT_PROMPTS)
                logits_elapsed_s += held_logits_s
                tier2_parity = _merge_tier2_subreports(tier2_orig, tier2_held)
            else:
                tier2_parity = tier2_orig

            if persistent_out is not None:
                (persistent_out / "tier2-parity.json").write_text(
                    json.dumps(tier2_parity, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            if not tier2_parity.get("passed", False):
                raise ParityGateError(f"Tier 2 Parity gate failed: {tier2_parity.get('failures')}")

            # 2. Sequential Tier 3 Parity: uncached eager reference vs cached + prefetched Triton variants
            tier3_parity = _run_tier3_suite(
                model_path=resolved_model,
                work_dir=work_dir,
                device=device,
                max_context=max_context,
                tier3_depth=effective_tier3_depth,
                vram_cache_mb=vram_cache_mb,
                ram_cache_mb=ram_cache_mb,
                no_verify=no_verify,
                sha256=sha256,
                verified_receipt=verified_receipt,
            )
            if persistent_out is not None:
                (persistent_out / "tier3-parity.json").write_text(
                    json.dumps(tier3_parity, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            enforce_parity_gates(tier2_parity, tier3_parity)

            model_info = {
                "path": str(resolved_model),
                "size_bytes": resolved_model.stat().st_size,
                "llama_cpp_dir": str(llama_paths.root_dir),
                "llama_logits_bin": str(llama_logits_bin),
                "llama_logits_elapsed_s": round(logits_elapsed_s, 3),
            }

            if parity_only:
                report = build_benchmark_report(
                    model_info=model_info,
                    tier2_parity=tier2_parity,
                    tier3_parity=tier3_parity,
                    parity_only=True,
                )
            else:
                qwen4_cells, ablations = _run_qwen4_timed_suite(
                    model_path=resolved_model,
                    work_dir=work_dir,
                    device=device,
                    max_context=max_context,
                    reps=reps,
                    vram_cache_mb=vram_cache_mb,
                    ram_cache_mb=ram_cache_mb,
                    no_verify=no_verify,
                    sha256=sha256,
                    verified_receipt=verified_receipt,
                )
                baselines: dict[str, Any] = {}
                if run_baselines:
                    llama_env = llama_subprocess_env(llama_paths.bin_dir)
                    llama_bench_bin = compile_llama_bench(llama_paths)
                    for comp_name, build_command in (
                        ("llama-baseline", baseline_llama_bench_command),
                        ("llama-tuned", tuned_llama_bench_command),
                    ):
                        baselines[comp_name] = run_llama_bench_cells(
                            comp_name,
                            build_command(llama_bench_bin, resolved_model, repetitions=reps),
                            env=llama_env,
                        )
                    baselines["magnitude"] = run_magnitude_benchmark(resolved_model, repetitions=reps)

                report = build_benchmark_report(
                    model_info=model_info,
                    tier2_parity=tier2_parity,
                    tier3_parity=tier3_parity,
                    qwen4_ssd_cells=qwen4_cells,
                    ablations=ablations,
                    baselines=baselines,
                    parity_only=False,
                )

            report["ac_power"] = {"at_start": ac_at_start, "at_end": ac_power_online()}
            if persistent_out is not None:
                (persistent_out / "benchmark-report.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            return report
        finally:
            if verified_receipt is not None and verified_receipt[0].is_file():
                verified_receipt[0].unlink()


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Internal isolated worker for qwen4-ssd benchmark.")
    parser.add_argument(
        "--worker",
        required=True,
        choices=("tier2", "tier2-score", "tier2-diag", "tier3-ref", "tier3-check", "bench-qwen4"),
    )
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--prompts-json", type=str)
    parser.add_argument("--ref-logits", type=str)
    parser.add_argument("--ref-topk", type=str, default=None)
    parser.add_argument("--cpu-logits", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--raw-out-json", type=str, default=None)
    parser.add_argument("--raw-json", type=str, default=None)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--break-router", action="store_true")
    parser.add_argument("--ref-meta", type=str)
    parser.add_argument("--out-ref", type=str)
    parser.add_argument("--out-topk", type=str, default=None)
    parser.add_argument("--no-triton", action="store_true")
    parser.add_argument("--prompt-kind", choices=("random", "real_text"), default="random")
    parser.add_argument("--corrupt-cached-slot", action="store_true")
    parser.add_argument("--out-json", required=True, type=str)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-context", type=int, default=4608)
    parser.add_argument("--tier3-depth", type=int, default=2048)
    parser.add_argument("--vram-cache-mb", type=float, default=None)
    parser.add_argument("--ram-cache-mb", type=float, default=None)
    parser.add_argument("--cache-policy", choices=("lfu", "lru"), default="lfu")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--include-depth-cells", action="store_true")
    parser.add_argument("--mode", choices=("cold", "warm"), default="warm")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--sha256", type=str, default=None)
    parser.add_argument("--verified-receipt", type=str, default=None)
    parser.add_argument(
        "--diag-mode",
        choices=("cached_triton", "cached_pytorch", "eager_triton", "eager_pytorch"),
        default="cached_triton",
    )
    parser.add_argument("--prompt-indices", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--out-logits", type=str, default=None)
    parser.add_argument("--compare-npz", type=str, default=None)
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument("--diag-dtype", choices=("bfloat16", "float32"), default="float32")
    args = parser.parse_args(argv)
    if args.worker != "tier2-score" and not args.model:
        parser.error(f"--model is required for --worker {args.worker}.")

    if args.worker == "tier2":
        return _worker_tier2(args)
    if args.worker == "tier2-score":
        return _worker_tier2_score(args)
    if args.worker == "tier2-diag":
        return _worker_tier2_diag(args)
    if args.worker == "tier3-ref":
        return _worker_tier3_ref(args)
    if args.worker == "tier3-check":
        return _worker_tier3_check(args)
    return _worker_bench_qwen4(args)


if __name__ == "__main__":
    raise SystemExit(_worker_main())


