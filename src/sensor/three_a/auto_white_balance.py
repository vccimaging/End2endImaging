"""Auto white balance (AWB) controller.

AWB decides white balance gains and never touches pixels. The ISP's
``WhiteBalance`` stage applies them.
"""

import torch

from ..cfa import check_pattern, color_masks


class AutoWhiteBalance:
    """Auto white balance controller.

    Methods:
        - ``"gray_world"``: gains that equalize the R, G, and B means, with the
          green gain fixed at 1.
        - ``"manual"``: the given gains, e.g. calibrated ones.

    The gains from the last call are stored in ``last_gains`` for inspection.
    """

    def __init__(self, method="gray_world", bayer_pattern="rggb"):
        """Initialize the controller.

        Args:
            method (str, optional): AWB method, ``"gray_world"`` or ``"manual"``.
                Defaults to ``"gray_world"``.
            bayer_pattern (str, optional): Bayer pattern of Bayer input, one of
                "rggb", "bggr", "grbg", "gbrg". Defaults to ``"rggb"``.

        Raises:
            ValueError: If ``method`` or ``bayer_pattern`` is not supported.
        """
        if method not in ("gray_world", "manual"):
            raise ValueError(f"Unknown AWB method: {method}")
        self.method = method
        self.bayer_pattern = check_pattern(bayer_pattern)
        self.last_gains = None

    def __call__(self, img, gains=None):
        """Pick white balance gains.

        Args:
            img (torch.Tensor): Raw Bayer image (B, 1, H, W) or linear RGB
                image (B, 3, H, W).
            gains (torch.Tensor, optional): Gains (R, G, B) for ``"manual"``,
                shape (3,) or (B, 3).

        Returns:
            torch.Tensor: Gains (R, G, B), shape (B, 3).

        Raises:
            ValueError: If ``"manual"`` is called without gains.
        """
        if self.method == "manual":
            if gains is None:
                raise ValueError("Manual AWB needs gains.")
            gains = torch.as_tensor(gains).expand(img.shape[0], 3)
        elif img.shape[1] == 1:
            gains = self._gray_world_bayer(img)
        else:
            gains = self._gray_world_rgb(img)
        self.last_gains = gains.detach()
        return gains

    def _gray_world_bayer(self, bayer):
        """Gray-world gains from a Bayer image (B, 1, H, W), averaging each color's samples."""
        _, _, H, W = bayer.shape
        r_mask, g_mask, b_mask = color_masks(H, W, self.bayer_pattern, device=bayer.device)

        # Average of each color's samples
        r_avg = torch.sum(bayer * r_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(r_mask)
        g_avg = torch.sum(bayer * g_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(g_mask)
        b_avg = torch.sum(bayer * b_mask.view(1, 1, H, W), dim=[2, 3]) / torch.sum(b_mask)

        # Gains that make the averages equal
        g_gain = torch.ones_like(g_avg)
        r_gain = g_avg / (r_avg + 1e-6)
        b_gain = g_avg / (b_avg + 1e-6)
        return torch.cat([r_gain, g_gain, b_gain], dim=1)  # (B, 3)

    def _gray_world_rgb(self, rgb):
        """Gray-world gains from an RGB image (B, 3, H, W)."""
        rgb_avg = torch.mean(rgb, dim=[2, 3], keepdim=True)
        g_avg = rgb_avg[:, 1:2, :, :]
        gains = g_avg / (rgb_avg + 1e-6)
        return gains.flatten(1)  # (B, 3)
