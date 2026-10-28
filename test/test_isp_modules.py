"""Regression tests for ISP module fixes.

Covers:
- OpenISP must construct as a proper ``nn.Module`` (regression: a missing
  ``super().__init__()`` call made construction raise ``AttributeError``).
- GammaCorrection.reset_augmentation() must be safe to call before any
  augmentation has been sampled (regression: it raised ``AttributeError``
  because ``gamma_param_org`` was created lazily in sample_augmentation()).
"""

import pytest
import torch
import torch.nn as nn

from src.isp.classical.gamma_correction import GammaCorrection
from src.isp.classical.white_balance import WhiteBalance
from src.isp.classical.pipeline import OpenISP


class TestOpenISPInit:
    """OpenISP must initialize the nn.Module machinery."""

    def test_openisp_constructs(self):
        """OpenISP() builds without raising (needs super().__init__())."""
        isp = OpenISP()
        assert isinstance(isp, nn.Module)

    def test_openisp_registers_pipeline_submodule(self):
        """The internal pipeline is registered as a child module."""
        isp = OpenISP()
        child_names = [name for name, _ in isp.named_children()]
        assert "isp_pipeline" in child_names


class TestGammaCorrectionAugmentationReset:
    """reset_augmentation() must not depend on sample_augmentation() running first."""

    def test_reset_before_sample_is_safe(self):
        """reset_augmentation() before any sampling must not raise."""
        gamma = GammaCorrection(gamma_param=2.2)
        gamma.reset_augmentation()
        assert torch.allclose(gamma.gamma_param, torch.tensor(2.2))

    def test_sample_then_reset_restores_original(self):
        """After sampling, reset_augmentation() restores the original gamma."""
        gamma = GammaCorrection(gamma_param=2.2)
        original = gamma.gamma_param.clone()
        gamma.sample_augmentation()
        gamma.reset_augmentation()
        assert torch.allclose(gamma.gamma_param, original)


class TestWhiteBalance:
    """Test the white balance stage: gains on Bayer and RGB input, and augmentation reset."""

    def test_gray_world_bayer_bggr(self):
        """Gray world on a BGGR mosaic equalizes channels and reports the gains."""
        bayer = torch.zeros(1, 1, 4, 4)
        bayer[..., 0::2, 0::2] = 0.2  # B
        bayer[..., 0::2, 1::2] = 0.5  # G
        bayer[..., 1::2, 0::2] = 0.5  # G
        bayer[..., 1::2, 1::2] = 0.25  # R
        wb = WhiteBalance(bayer_pattern="bggr", method="gray_world")
        out = wb(bayer)
        assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-4)
        assert torch.allclose(wb.last_gains, torch.tensor([[2.0, 1.0, 2.5]]), atol=1e-4)

    def test_calibrated_gains_rgb(self):
        """Without a controller the calibrated gains apply, and reverse() undoes them."""
        wb = WhiteBalance(white_balance=(2.0, 1.0, 1.8))
        rgb = torch.rand(2, 3, 4, 4)
        out = wb(rgb)
        assert torch.allclose(out, rgb * torch.tensor([2.0, 1.0, 1.8]).view(1, 3, 1, 1))
        assert torch.allclose(wb.reverse(out), rgb, atol=1e-6)

    def test_reset_before_sample(self):
        """reset_augmentation before sample_augmentation is a no-op."""
        wb = WhiteBalance(white_balance=(2.0, 1.0, 1.8))
        wb.reset_augmentation()
        assert torch.allclose(wb.white_balance, torch.tensor([2.0, 1.0, 1.8]))

    def test_unknown_method(self):
        """An unknown method fails at construction."""
        with pytest.raises(ValueError):
            WhiteBalance(method="naive")
