"""Unprocess: sRGB images back to linear camera RGB, to build simulated scenes."""

import copy

import torch.nn as nn

from .color_matrix import ColorCorrectionMatrix
from .gamma_correction import GammaCorrection
from .white_balance import WhiteBalance


class Unprocess(nn.Module):
    """Inverse ISP with a fixed calibration, the scene stage of the simulation.

    Inverts gamma, then the color matrix and the white balance when given, as in
    "Unprocessing Images for Learned Raw Denoising" (CVPR 2019). It holds its own
    copy of the calibration, so augmenting the output ISP during training does not
    change the simulated scenes.

    Attributes:
        gamma (GammaCorrection): Gamma to invert.
        ccm (ColorCorrectionMatrix or None): Color matrix to invert.
        wb (WhiteBalance or None): White balance to invert.
    """

    def __init__(self, gamma_param=2.2, color_matrix=None, white_balance=None):
        """Initialize from calibration values.

        Args:
            gamma_param (float, optional): Gamma. Defaults to 2.2.
            color_matrix (list, optional): Color matrix, 3x3 or 4x3 with a bias
                row. None skips the color matrix. Defaults to None.
            white_balance (tuple, optional): White balance gains (R, G, B). None
                skips the white balance. Defaults to None.
        """
        super().__init__()
        self.gamma = GammaCorrection(gamma_param=gamma_param)
        self.ccm = ColorCorrectionMatrix(ccm_matrix=color_matrix) if color_matrix is not None else None
        self.wb = WhiteBalance(white_balance=white_balance) if white_balance is not None else None

    @classmethod
    def from_isp(cls, isp):
        """Copy the calibrated gamma, color matrix, and white balance stages of an ISP.

        The copies are reset to the calibration, so an ISP augmented at the time
        of the call gives the same result.

        Args:
            isp (nn.Module): ISP with a ``gamma`` stage and optional ``ccm`` and
                ``wb`` stages, e.g. ``InvertibleISP``, ``MonoISP``, ``GammaISP``.

        Returns:
            Unprocess: Inverse of the ISP's calibrated color stages.

        Raises:
            ValueError: If the ISP has no ``gamma`` stage.
        """
        if not isinstance(getattr(isp, "gamma", None), GammaCorrection):
            raise ValueError(
                f"{type(isp).__name__} has no gamma stage to invert; pass Camera(unprocess=...) instead."
            )
        unprocess = cls()
        for name in ("gamma", "ccm", "wb"):
            stage = getattr(isp, name, None)
            if stage is not None:
                stage = copy.deepcopy(stage)
                stage.reset_augmentation()
            setattr(unprocess, name, stage)
        return unprocess

    @property
    def white_balance(self):
        """White balance gains (R, G, B) that ``forward`` removes, or None."""
        return self.wb.white_balance if self.wb is not None else None

    def forward(self, img):
        """Unprocess an sRGB image to unbalanced linear camera RGB.

        Args:
            img: sRGB image, shape (B, C, H, W), range [0, 1].

        Returns:
            Linear camera RGB, shape (B, C, H, W), range [0, 1].
        """
        img = self.gamma.reverse(img)
        if self.ccm is not None:
            img = self.ccm.reverse(img)
        if self.wb is not None:
            img = self.wb.reverse(img)
        return img
