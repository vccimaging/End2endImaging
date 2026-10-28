"""White balance (WB)."""

import random

import torch
import torch.nn as nn

from ...sensor.cfa import check_pattern, color_masks


def gray_world_gains(img, bayer_pattern="rggb"):
    """Gray-world white balance gains: equalize the R, G, and B means, green gain fixed at 1.

    This is the image statistic behind gray-world auto white balance. The
    ``WhiteBalance`` stage and the AWB controller in ``src.camera`` both use it.

    Args:
        img: Bayer image [B, 1, H, W] (each color averaged over its own samples)
            or RGB image [B, 3, H, W].
        bayer_pattern: Bayer pattern for Bayer input, one of "rggb", "bggr", "grbg", "gbrg".

    Returns:
        gains: RGB gains, shape [B, 3].
    """
    if img.shape[1] == 1:
        _, _, H, W = img.shape
        r_mask, g_mask, b_mask = color_masks(H, W, bayer_pattern, device=img.device)

        # Average of each color's samples
        r_avg = torch.sum(img * r_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(r_mask)
        g_avg = torch.sum(img * g_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(g_mask)
        b_avg = torch.sum(img * b_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(b_mask)

        # Gains that make the averages equal
        g_gain = torch.ones_like(g_avg)
        r_gain = g_avg / (r_avg + 1e-6)
        b_gain = g_avg / (b_avg + 1e-6)
        return torch.cat([r_gain, g_gain, b_gain], dim=1)

    rgb_avg = torch.mean(img, dim=[2, 3], keepdim=True)
    g_avg = rgb_avg[:, 1:2, :, :]
    gains = g_avg / (rgb_avg + 1e-6)
    return gains.flatten(1)


class WhiteBalance(nn.Module):
    """White balance (WB): multiplies each color by its gain.

    With ``method="manual"`` the calibrated ``white_balance`` gains are applied;
    with ``method="gray_world"`` the gains are estimated from each input and
    stored in ``last_gains``. ``reverse()`` always inverts the calibrated gains
    (used to unprocess images).
    """

    def __init__(self, white_balance=(2.0, 1.0, 1.8), bayer_pattern="rggb", method="manual"):
        """Initialize white balance.

        Args:
            white_balance: Calibrated RGB gains, shape [3].
            bayer_pattern: Bayer pattern for Bayer input, one of "rggb", "bggr", "grbg", "gbrg".
            method: "manual" applies ``white_balance``; "gray_world" estimates
                the gains from each input.

        Raises:
            ValueError: If ``method`` or ``bayer_pattern`` is not supported.
        """
        super().__init__()
        if method not in ("manual", "gray_world"):
            raise ValueError(f"Unknown white balance method: {method}")
        self.method = method
        self.bayer_pattern = check_pattern(bayer_pattern)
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
        if self.method == "gray_world":
            gains = gray_world_gains(input_tensor, self.bayer_pattern)
            self.last_gains = gains.detach()
        else:
            gains = self.white_balance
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
