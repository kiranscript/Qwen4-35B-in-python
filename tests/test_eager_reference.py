"""The package ships one decode/prefill compute path (Triton); the eager reference lives in the tests (ADR-0008)."""

from __future__ import annotations

import inspect

import qwen4_ssd.model as package_model
import qwen4_ssd.quant as package_quant
from qwen4_ssd.loader import load_gguf
from qwen4_ssd.model import GatedDeltaNet, MoEExperts, QuantLinear
from qwen4_ssd.residency import ResidencyManager


def test_package_has_no_eager_reference_path() -> None:
    assert not hasattr(package_quant, "ref_quant_linear")
    assert not hasattr(package_quant, "ref_moe")
    assert not hasattr(package_model, "ref_quant_linear")
    for fn in (load_gguf, QuantLinear.__init__, MoEExperts.set_streaming, ResidencyManager.execute_decode):
        assert "use_triton" not in inspect.signature(fn).parameters, fn
    for cls in (QuantLinear, GatedDeltaNet, MoEExperts, ResidencyManager):
        assert not any("use_triton" in name or "ref_slots" in name for name in vars(cls)), cls
