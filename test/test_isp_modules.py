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


class TestColorMatrixAugmentationReset:
    """reset_augmentation() is safe before any augmentation, for the CCM and whole ISP."""

    def test_reset_before_sample(self):
        from src.isp import InvertibleISP

        isp = InvertibleISP(color_matrix=[[1.5, -0.3, -0.2], [-0.2, 1.4, -0.2], [0.0, -0.4, 1.4]])
        original = isp.ccm.ccm_matrix.clone()
        isp.reset_augmentation()
        assert torch.equal(isp.ccm.ccm_matrix, original)
        isp.sample_augmentation()
        isp.reset_augmentation()
        assert torch.equal(isp.ccm.ccm_matrix, original)


class TestDeadPixelCorrection:
    """Dead pixel correction compares same-color Bayer neighbors and keeps the border."""

    def mosaic_dn(self, r, g, b, size=16):
        from src.sensor.cfa import mosaic

        rgb = torch.zeros(1, 3, size, size)
        rgb[:, 0], rgb[:, 1], rgb[:, 2] = r, g, b
        return mosaic(rgb, "rggb") * (1023 - 64) + 64

    def test_uniform_color_unchanged(self):
        """A saturated uniform color has no dead pixels, so nothing changes, border included."""
        from src.isp.classical.dead_pixel import DeadPixelCorrection

        bayer = self.mosaic_dn(0.8, 0.1, 0.05)
        assert torch.allclose(DeadPixelCorrection(threshold=30)(bayer), bayer)

    def test_hot_pixel_corrected(self):
        """A hot pixel is replaced by the mean of its same-color neighbors."""
        from src.isp.classical.dead_pixel import DeadPixelCorrection

        bayer = self.mosaic_dn(0.5, 0.5, 0.5)
        hot = bayer.clone()
        hot[0, 0, 8, 8] = 1023.0
        out = DeadPixelCorrection(threshold=30)(hot)
        assert torch.allclose(out, bayer, atol=1e-3)


class TestOpenISPUniformScene:
    """OpenISP keeps a uniform gray scene uniform, corners included."""

    def test_uniform_gray(self):
        bayer = torch.full((1, 1, 32, 32), 0.5 * (1023 - 64) + 64)
        rgb = OpenISP()(bayer)
        assert torch.allclose(rgb, rgb[:, :, 16:17, 16:17].expand_as(rgb), atol=1e-4)


class TestRawPacking:
    """bayer2rggb packs a Bayer mosaic by 2x2 position and normalizes it; rggb2bayer inverts it."""

    def test_positions_and_levels(self):
        """Channels are the (0,0), (0,1), (1,0), (1,1) pixels; black -> 0, white -> 1."""
        from src.isp import bayer2rggb

        bayer = torch.tensor([[64.0, 1023.0], [543.5, 64.0]]).repeat(2, 2)
        rggb = bayer2rggb(bayer[None, None], black_level=64, white_level=1023)
        assert rggb.shape == (1, 4, 2, 2)
        assert rggb[0, :, 0, 0].tolist() == pytest.approx([0.0, 1.0, 0.5, 0.0])

    def test_round_trip(self):
        from src.isp import bayer2rggb, rggb2bayer

        bayer = torch.randint(64, 1024, (2, 1, 8, 6)).float()
        assert torch.allclose(rggb2bayer(bayer2rggb(bayer, 64, 1023), 64, 1023), bayer)

    def test_single_image(self):
        """(H, W) Bayer packs to (4, H/2, W/2); (4, h, w) unpacks to (1, 2h, 2w)."""
        from src.isp import bayer2rggb, rggb2bayer

        assert bayer2rggb(torch.rand(8, 8), 0.0, 1.0).shape == (4, 4, 4)
        assert rggb2bayer(torch.rand(4, 4, 4), 0.0, 1.0).shape == (1, 8, 8)
