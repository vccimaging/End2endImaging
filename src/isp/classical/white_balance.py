"""White balance (WB)."""

import random

import torch
import torch.nn as nn

from ...sensor.cfa import check_pattern, color_masks


class WhiteBalance(nn.Module):
    """White balance (WB): multiplies each color by its gain.

    The gains come from an auto white balance controller
    (``src.sensor.three_a.AutoWhiteBalance``) when one is given, else the
    calibrated ``white_balance`` gains. ``reverse()`` always inverts the
    calibrated gains (used to unprocess images).
    """

    def __init__(self, white_balance=(2.0, 1.0, 1.8), bayer_pattern="rggb", awb=None):
        """Initialize white balance.

        Args:
            white_balance: Calibrated RGB gains, shape [3].
            bayer_pattern: Bayer pattern for Bayer input, one of "rggb", "bggr", "grbg", "gbrg".
            awb: Optional ``AutoWhiteBalance`` controller that picks the gains for
                each input. None applies ``white_balance``.
        """
        super().__init__()
        self.bayer_pattern = check_pattern(bayer_pattern)
        self.register_buffer('white_balance', torch.tensor(white_balance))
        self.awb = awb

    def sample_augmentation(self):
        """Sample augmentation for synthetic data generation.

        Perturbs the white balance gains with Gaussian noise, caching the
        original gains on first call so they can be restored later.
        """
        if not hasattr(self, "white_balance_org"):
            self.white_balance_org = self.white_balance
        self.white_balance = self.white_balance_org + torch.randn_like(self.white_balance_org) * 0.1

    def reset_augmentation(self):
        """Reset augmentation for evaluation by restoring the original gains.

        No-op if no augmentation has been sampled yet.
        """
        if hasattr(self, "white_balance_org"):
            self.white_balance = self.white_balance_org

    def apply_wb_bayer(self, bayer, gains):
        """Apply white balance gains to a Bayer pattern image.

        Args:
            bayer: Input tensor of shape [B, 1, H, W].
            gains: RGB gains, shape [3] or [B, 3].

        Returns:
            bayer_wb: Output tensor with same shape as input.
        """
        _, _, H, W = bayer.shape
        r_mask, g_mask, b_mask = color_masks(H, W, self.bayer_pattern, device=bayer.device)
        gains = gains.reshape(-1, 3)

        bayer_wb = bayer.clone()
        bayer_wb = bayer_wb * (
            r_mask.view(1, 1, H, W) * gains[:, 0].reshape(-1, 1, 1, 1)
            + g_mask.view(1, 1, H, W) * gains[:, 1].reshape(-1, 1, 1, 1)
            + b_mask.view(1, 1, H, W) * gains[:, 2].reshape(-1, 1, 1, 1)
        )
        return bayer_wb

    def apply_wb_rgb(self, rgb, gains):
        """Apply white balance gains to an RGB image.

        Args:
            rgb: Input tensor of shape [B, 3, H, W].
            gains: RGB gains, shape [3] or [B, 3].

        Returns:
            rgb_wb: Output tensor with same shape as input.
        """
        return rgb * gains.reshape(-1, 3, 1, 1)

    def forward(self, input_tensor):
        """White balance (WB).

        Args:
            input_tensor: Input tensor of shape [B, 1, H, W] or [B, 3, H, W].

        Returns:
            output_tensor: Output tensor [B, 1, H, W] or [B, 3, H, W].
        """
        gains = self.white_balance if self.awb is None else self.awb(input_tensor)
        if input_tensor.shape[1] == 1:
            return self.apply_wb_bayer(input_tensor, gains)
        else:
            return self.apply_wb_rgb(input_tensor, gains)

    def reverse(self, img):
        """Inverse white balance with the calibrated ``white_balance`` gains (differentiable).
        
        Args:
            img: Input tensor of shape [3, H, W] or [B, 3, H, W].
            
        Returns:
            rgb_unbalanced: Output tensor with inverse white balance applied.
        """
        # Compute inverse gains
        inv_gains = 1.0 / self.white_balance  # [3]

        # Apply inverse gains (differentiable element-wise division)
        if img.dim() == 3:
            # Shape: [3, H, W]
            rgb_unbalanced = img * inv_gains.view(3, 1, 1)
        else:
            # Shape: [B, 3, H, W]
            rgb_unbalanced = img * inv_gains.view(1, 3, 1, 1)

        return rgb_unbalanced

    def safe_reverse_awb(self, img):
        """Inverse auto white balance with highlight-safe gains.

        Applies inverse white balance gains while attenuating the correction in
        bright (near-saturated) regions to avoid pushing highlights out of range.

        Args:
            img: Input tensor of shape [3, H, W] or [B, 3, H, W].

        Returns:
            rgb_unbalanced: Output tensor with inverse white balance applied,
                same shape as input.

        Raises:
            ValueError: If img is not 3- or 4-dimensional.

        Reference:
            https://github.com/google-research/google-research/blob/master/unprocessing/unprocess.py#L92C1-L102C28
        """
        r_gain = self.white_balance[0]
        g_gain = self.white_balance[1]
        b_gain = self.white_balance[2]

        # Safely inverse AWB
        if len(img.shape) == 3:
            white_balance = (
                torch.tensor([1.0 / r_gain, 1.0 / g_gain, 1.0 / b_gain], device=img.device)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )

            gray = torch.mean(img, dim=0, keepdim=True)
            inflection = 0.9
            mask = (torch.clamp(gray - inflection, min=0.0) / (1.0 - inflection)) ** 2.0
            safe_gains = torch.max(mask + (1.0 - mask) * white_balance, white_balance)

            rgb_unbalanced = img * safe_gains

        elif len(img.shape) == 4:
            white_balance = (
                torch.tensor([1.0 / r_gain, 1.0 / g_gain, 1.0 / b_gain], device=img.device)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .unsqueeze(0)
            )

            gray = torch.mean(img, dim=1, keepdim=True)
            inflection = 0.9
            mask = (torch.clamp(gray - inflection, min=0.0) / (1.0 - inflection)) ** 2.0
            safe_gains = torch.max(mask + (1.0 - mask) * white_balance, white_balance)

            rgb_unbalanced = img * safe_gains

        else:
            raise ValueError("Invalid rgb shape")

        return rgb_unbalanced
