"""
Tests for src/trainer/ - datasets and losses.
"""

import torch
from PIL import Image

from src.trainer import PhotographicDataset, SSIMLoss


class TestPhotographicDatasetEval:
    """Evaluation samples are the same in every epoch and run."""

    def test_eval_sample_is_deterministic(self, tmp_path):
        for i in range(3):
            Image.new("RGB", (64, 64), (60 * i, 120, 140)).save(tmp_path / f"{i}.png")
        ds = PhotographicDataset(str(tmp_path), img_res=32, iso_range=(100, 1600), is_train=False)
        for idx in range(len(ds)):
            a, b = ds[idx], ds[idx]
            assert torch.equal(a["iso"], b["iso"])
            assert torch.equal(a["field_center"], b["field_center"])
        assert len({float(ds[i]["iso"]) for i in range(len(ds))}) > 1  # still varied across samples


class TestSSIMLoss:
    """SSIM loss works for any channel count."""

    def test_rgb_input(self):
        torch.manual_seed(0)
        loss = SSIMLoss()
        a = torch.rand(2, 3, 32, 32)
        assert loss(a, a).item() < 1e-6
        assert loss(a, torch.rand(2, 3, 32, 32)).item() > 0.1

    def test_channel_count_can_change(self):
        loss = SSIMLoss()
        gray = torch.rand(1, 1, 16, 16)
        rgb = torch.rand(1, 3, 16, 16)
        assert loss(gray, gray).item() < 1e-6
        assert loss(rgb, rgb).item() < 1e-6
        assert loss(gray, gray).item() < 1e-6
