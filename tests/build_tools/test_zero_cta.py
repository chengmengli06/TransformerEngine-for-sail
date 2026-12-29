# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check optional PPU adapter selection without requiring PPU hardware."""

from build_tools.pytorch import zero_cta_extensions


def test_zero_cta_sdk_detection(tmp_path, monkeypatch):
    """Both the compiler and the PCCL device header are required."""
    monkeypatch.setenv("PCCL_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    compiler = tmp_path / "hgcc"
    compiler.touch(mode=0o755)
    assert not zero_cta_extensions("csrc")
    (tmp_path / "include").mkdir()
    (tmp_path / "include/pccl_device.h").touch()
    for root in ("csrc", "transformer_engine/pytorch/csrc"):
        (adapter,) = zero_cta_extensions(root)
        assert adapter.name == "transformer_engine._te_pccl_zero_cta"
        assert adapter.sources == [f"{root}/mega_moe_zero_cta.cu"]
    compiler.unlink()
    assert not zero_cta_extensions("csrc")
