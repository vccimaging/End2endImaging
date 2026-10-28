"""Auto white balance (AWB)."""

import random

import torch
import torch.nn as nn

from .demosaic import Demosaic


class AutoWhiteBalance(nn.Module):
    """Auto white balance (AWB).

    ``reverse()`` always inverts the calibrated ``white_balance`` gains (used to
    unprocess images). Gains estimated by ``gray_world`` are stored in
    ``last_gains`` for inspection.
    """

    def __init__(self, awb_method="gray_world", white_balance=(2.0, 1.0, 1.8), bayer_pattern="rggb"):
        """Initialize auto white balance.

        Args:
            awb_method: AWB method, "gray_world" or "manual".
            white_balance: RGB white balance for manual AWB, shape [3].
            bayer_pattern: Bayer pattern for Bayer input, one of "rggb", "bggr", "grbg", "gbrg".
        """
        super().__init__()
        self.awb_method = awb_method
        self.bayer_pattern = bayer_pattern.lower()
        self.register_buffer('white_balance', torch.tensor(white_balance))
        self.last_gains = None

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

    def apply_awb_bayer(self, bayer):
        """Apply white balance to Bayer pattern image.

        Args:
            bayer: Input tensor of shape [B, 1, H, W].

        Returns:
            bayer_wb: Output tensor with same shape as input.

        Raises:
            ValueError: If awb_method is not "gray_world" or "manual".
        """
        B, _, H, W = bayer.shape

        # Create masks for R, G, B pixels from the Bayer pattern
        offsets = Demosaic._BAYER_OFFSETS[self.bayer_pattern]
        masks = torch.zeros((3, H, W), device=bayer.device)
        for c, name in ((0, "r"), (1, "gr"), (1, "gb"), (2, "b")):
            r0, c0 = offsets[name]
            masks[c, r0::2, c0::2] = 1
        r_mask, g_mask, b_mask = masks

        # Apply masks to extract color channels
        r = bayer * r_mask.view(1, 1, H, W)
        g = bayer * g_mask.view(1, 1, H, W)
        b = bayer * b_mask.view(1, 1, H, W)

        if self.awb_method == "gray_world":
            # Calculate average for each channel (excluding zeros)
            r_avg = torch.sum(r, dim=[2, 3]) / torch.sum(r_mask)
            g_avg = torch.sum(g, dim=[2, 3]) / torch.sum(g_mask)
            b_avg = torch.sum(b, dim=[2, 3]) / torch.sum(b_mask)

            # Calculate white balance to make averages equal
            g_gain = torch.ones_like(g_avg)
            r_gain = g_avg / (r_avg + 1e-6)
            b_gain = g_avg / (b_avg + 1e-6)
            self.last_gains = torch.cat([r_gain, g_gain, b_gain], dim=1).detach()  # (B, 3)

            # Apply gains
            bayer_wb = bayer.clone()
            bayer_wb = bayer_wb * (
                r_mask.view(1, 1, H, W) * r_gain.view(B, 1, 1, 1)
                + g_mask.view(1, 1, H, W) * g_gain.view(B, 1, 1, 1)
                + b_mask.view(1, 1, H, W) * b_gain.view(B, 1, 1, 1)
            )

        elif self.awb_method == "manual":
            # Apply manual gains
            bayer_wb = bayer.clone()
            bayer_wb = bayer_wb * (
                r_mask.view(1, 1, H, W) * self.white_balance[0]
                + g_mask.view(1, 1, H, W) * self.white_balance[1]
                + b_mask.view(1, 1, H, W) * self.white_balance[2]
            )
        else:
            raise ValueError(f"Unknown AWB method: {self.awb_method}")

        return bayer_wb

    def apply_awb_rgb(self, rgb):
        """Apply white balance to RGB image.

        Args:
            rgb: Input tensor of shape [B, 3, H, W].

        Returns:
            rgb_wb: Output tensor with same shape as input.

        Raises:
            ValueError: If awb_method is not "gray_world" or "manual".
        """
        if self.awb_method == "gray_world":
            # Calculate average for each channel
            rgb_avg = torch.mean(rgb, dim=[2, 3], keepdim=True)

            # Calculate gains to make averages equal
            g_avg = rgb_avg[:, 1:2, :, :]
            gains = g_avg / (rgb_avg + 1e-6)
            self.last_gains = gains.flatten(1).detach()  # (B, 3)

            # Apply gains
            rgb_wb = rgb * gains

        elif self.awb_method == "manual":
            # Apply manual gains
            rgb_wb = rgb * self.white_balance.view(1, 3, 1, 1)
        
        else:
            raise ValueError(f"Unknown AWB method: {self.awb_method}")

        return rgb_wb

    def forward(self, input_tensor):
        """Auto White Balance (AWB).

        Args:
            input_tensor: Input tensor of shape [B, 1, H, W] or [B, 3, H, W].

        Returns:
            output_tensor: Output tensor [B, 1, H, W] or [B, 3, H, W].
        """
        if input_tensor.shape[1] == 1:
            return self.apply_awb_bayer(input_tensor)
        else:
            return self.apply_awb_rgb(input_tensor)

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
