"""Dead pixel correction (DPC)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeadPixelCorrection(nn.Module):
    """Dead pixel correction (DPC).

    Detects and corrects dead/stuck pixels by comparing each pixel to its
    same-color neighbors. A pixel is defective when it differs from every
    neighbor by more than ``threshold``, so edges and the neighbors of a dead
    pixel are kept, and it is replaced by the neighbors' mean. In a Bayer
    mosaic, same-color pixels sit 2 pixels apart for every pattern, so the
    neighborhood is a ``kernel_size`` x ``kernel_size`` grid with stride 2.

    Note: Uses differentiable operations (mean instead of median, soft mask).

    Reference:
        [1] https://github.com/QiuJueqin/fast-openISP/blob/master/modules/dpc.py
    """

    def __init__(self, threshold=0.1, kernel_size=3, soft_blend=True, temperature=0.01):
        """Initialize dead pixel correction.

        Args:
            threshold: Threshold for detecting dead pixels (as fraction of max value).
            kernel_size: Neighborhood size in same-color pixels (must be odd).
            soft_blend: If True, use differentiable soft blending. If False, use hard threshold.
            temperature: Temperature for soft sigmoid blending (lower = sharper transition).
        """
        super().__init__()
        self.threshold = threshold
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.soft_blend = soft_blend
        self.temperature = temperature

        # One-hot kernels that pick each neighbor (excluding the center pixel)
        n = self.kernel_size**2
        kernels = torch.eye(n).view(n, 1, self.kernel_size, self.kernel_size)
        kernels = torch.cat([kernels[: n // 2], kernels[n // 2 + 1 :]])
        self.register_buffer("neighbor_kernels", kernels)

    def forward(self, bayer):
        """Dead Pixel Correction (differentiable).

        Args:
            bayer (torch.Tensor): Input bayer image [B, 1, H, W], data range [0, 1].

        Returns:
            bayer_corrected (torch.Tensor): Corrected bayer image [B, 1, H, W].
        """
        # Same-color neighbors are 2 pixels apart; reflect padding by an even
        # amount keeps the CFA phase at the border
        padding = 2 * (self.kernel_size // 2)
        bayer_pad = F.pad(bayer, (padding, padding, padding, padding), mode="reflect")

        # Same-color neighbors of each pixel, [B, kernel_size**2 - 1, H, W]
        neighbors = F.conv2d(bayer_pad, self.neighbor_kernels.to(bayer.dtype), dilation=2)
        local_mean = neighbors.mean(dim=1, keepdim=True)

        # Defective only if the pixel differs from every neighbor
        diff = torch.abs(bayer - neighbors).amin(dim=1, keepdim=True)

        if self.soft_blend:
            # Soft differentiable blending using sigmoid
            # blend_weight approaches 1 when diff >> threshold (use local_mean)
            # blend_weight approaches 0 when diff << threshold (use original)
            blend_weight = torch.sigmoid((diff - self.threshold) / self.temperature)
            result = (1 - blend_weight) * bayer + blend_weight * local_mean
        else:
            # Hard threshold (not differentiable through the mask)
            mask = (diff > self.threshold).float()
            result = (1 - mask) * bayer + mask * local_mean

        return result

    def reverse(self, bayer):
        """Reverse dead pixel correction (identity).

        Note: Dead pixel correction is a lossy operation that cannot be reversed.
        This returns the input unchanged.

        Args:
            bayer (torch.Tensor): Input bayer image [B, 1, H, W].

        Returns:
            bayer (torch.Tensor): Input unchanged.
        """
        # Dead pixel correction cannot be reversed; return input as-is
        return bayer
