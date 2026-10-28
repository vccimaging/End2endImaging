"""Image Signal Processing (ISP) pipeline converts RAW bayer images to RGB images.

This file contains the following common ISP pipelines:
    1. Simple ISP
    2. Invertible ISP
    3. OpenISP

Reference:
    [1] Architectural Analysis of a Baseline ISP Pipeline. https://link.springer.com/chapter/10.1007/978-94-017-9987-4_2.
"""

import torch
import torch.nn as nn

from .anti_alising import AntiAliasingFilter
from .black_level import BlackLevelCompensation
from .color_matrix import ColorCorrectionMatrix
from .dead_pixel import DeadPixelCorrection
from .demosaic import Demosaic
from .denoise import Denoise
from .gamma_correction import GammaCorrection
from .lens_shading import LensShadingCorrection
from .white_balance import AutoWhiteBalance




class SimpleISP(nn.Module):
    """Simple ISP pipeline with the most basic modules."""

    def __init__(
        self,
        bit=10,
        black_level=64,
        bayer_pattern="rggb",
        color_matrix=None,
        gamma_param=2.2,
    ):
        """Initialize the simple ISP pipeline.

        Args:
            bit (int): Bit depth of the input bayer image. Default 10.
            black_level (float): Black level value to subtract. Default 64.
            bayer_pattern (str): Bayer pattern of the input. Default "rggb".
            color_matrix (optional): Color correction matrix. If None, the
                ColorCorrectionMatrix module uses its default.
            gamma_param (float): Gamma parameter. Default 2.2.
        """
        super().__init__()

        self.bit = bit
        self.black_level = black_level
        self.bayer_pattern = bayer_pattern
        self.color_matrix = color_matrix
        self.gamma_param = gamma_param

        self.isp = nn.Sequential(
            BlackLevelCompensation(bit=bit, black_level=black_level),
            Demosaic(bayer_pattern=bayer_pattern, method="bilinear"),
            AutoWhiteBalance(awb_method="gray_world"),
            ColorCorrectionMatrix(ccm_matrix=color_matrix),
            GammaCorrection(gamma_param=gamma_param),
        )

    def forward(self, bayer_nbit):
        """Run the simple ISP pipeline on a RAW bayer image.

        Args:
            bayer_nbit: Input tensor of shape [B, 1, H, W], data range
                [~black_level, 2^bit-1].

        Returns:
            rgb: RGB image of shape [B, 3, H, W], data range [0, 1].
        """
        return self.isp(bayer_nbit)


class InvertibleISP(nn.Module):
    """Invertible and differentiable Bayer-sRGB ISP pipeline.

    Reference:
        [1] Architectural Analysis of a Baseline ISP Pipeline. https://link.springer.com/chapter/10.1007/978-94-017-9987-4_2. (page 23, 50)
    """

    def __init__(
        self,
        bit=10,
        black_level=64,
        bayer_pattern="rggb",
        white_balance=(2.0, 1.0, 1.8),
        color_matrix=None,
        gamma_param=2.2,
    ):
        """Initialize the invertible ISP pipeline.

        Args:
            bit (int): Bit depth of the input bayer image. Default 10.
            black_level (float): Black level value to subtract. Default 64.
            bayer_pattern (str): Bayer pattern of the input. Default "rggb".
            white_balance (tuple): Manual white balance gains (R, G, B).
                Default (2.0, 1.0, 1.8).
            color_matrix (optional): Color correction matrix. If None, the
                ColorCorrectionMatrix module uses its default.
            gamma_param (float): Gamma parameter. Default 2.2.
        """
        super().__init__()

        self.bit = bit
        self.black_level = black_level
        self.bayer_pattern = bayer_pattern
        self.white_balance = white_balance
        self.color_matrix = color_matrix
        self.gamma_param = gamma_param

        self.blc = BlackLevelCompensation(bit=bit, black_level=black_level)
        self.demosaic = Demosaic(bayer_pattern=bayer_pattern, method="malvar")
        self.awb = AutoWhiteBalance(
            awb_method="manual", white_balance=white_balance, bayer_pattern=bayer_pattern
        )
        self.ccm = ColorCorrectionMatrix(ccm_matrix=color_matrix)
        self.gamma = GammaCorrection(gamma_param=gamma_param)

        self.isp = nn.Sequential(
            self.blc,
            self.demosaic,
            self.awb,
            self.ccm,
            self.gamma,
        )

    def forward(self, bayer_nbit):
        """A basic differentiable and invertible ISP pipeline.

        Args:
            bayer_nbit: Input tensor of shape [B, 1, H, W], data range [~black_level, 2^bit-1].

        Returns:
            rgb: Output tensor of shape [B, 3, H, W], data range [0, 1].
        """
        img = self.isp(bayer_nbit)
        return img

    def reverse(self, img):
        """Inverse ISP.

        Args:
            img: Input tensor of shape [B, 3, H, W], data range [0, 1].

        Returns:
            bayer_Nbit: Output tensor of shape [B, 1, H, W], data range [~black_level, 2^bit-1].
        """
        img = self.gamma.reverse(img)
        img = self.ccm.reverse(img)
        img = self.awb.reverse(img)
        bayer = self.demosaic.reverse(img)
        bayer = self.blc.reverse(bayer)
        return bayer


class OpenISP(nn.Module):
    """Image Signal Processing (ISP).

    Reference:
        [1] Architectural Analysis of a Baseline ISP Pipeline. https://link.springer.com/chapter/10.1007/978-94-017-9987-4_2.
        [2] https://github.com/QiuJueqin/fast-openISP/tree/master
    """

    def __init__(self, bit=10, black_level=64, bayer_pattern="rggb"):
        """Initialize the OpenISP pipeline.

        Args:
            bit (int): Bit depth of the input bayer image. Default 10.
            black_level (float): Black level value to subtract. Default 64.
            bayer_pattern (str): Bayer pattern of the input. Default "rggb".
        """
        super().__init__()

        self.bit = bit
        self.black_level = black_level
        self.bayer_pattern = bayer_pattern

        # DPC
        self.dead_pixel_threshold = 30

        # AAF
        self.raw_denoise_method = "none"  # "bilateral"

        # CFA
        self.bayer_pattern = bayer_pattern
        self.demosaic_method = "bilinear"  # "malvar"

        # AWB
        self.awb_method = "naive"
        self.awb_gains = [2.0, 1.0, 1.8]

        # CCM
        # Reference data from https://github.com/QiuJueqin/fast-openISP/blob/master/configs/nikon_d3200.yaml#L57
        # Alternative data from https://github.com/timothybrooks/hdr-plus/blob/master/src/finish.cpp#L626
        self.ccm_matrix = [
            [1.8506, -0.7920, -0.0605],
            [-0.1562, 1.6455, -0.4912],
            [0.0176, -0.5439, 1.5254],
            [0.0, 0.0, 0.0],
        ]

        # GC
        self.gamma_param = 2.2

        self.isp_pipeline = nn.Sequential(
            # 1. Sensor correction
            DeadPixelCorrection(threshold=30),
            BlackLevelCompensation(bit=bit, black_level=black_level),
            LensShadingCorrection(shading_map=None),
            # 2. Before demosaic, remove moiré pattern, denoise, and deblur
            AntiAliasingFilter(method=None),
            Denoise(method=None),
            # 3. Demosaic, process in rgb space
            Demosaic(bayer_pattern=bayer_pattern, method="bilinear"),
            AutoWhiteBalance(awb_method="gray_world"),
            ColorCorrectionMatrix(ccm_matrix=self.ccm_matrix),
            GammaCorrection(gamma_param=self.gamma_param),
            # 4. Convert to ycrcb space and do image enhancement
        )

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)

    def forward(self, bayer_nbit):
        """Process single RAW bayer image with a naive ISP pipeline.

        Args:
            bayer_nbit: Input tensor of shape [B, 1, H, W], data range [~black_level, 2^bit-1]

        Returns:
            rgb: RGB image, shape (B, 3, H, W), data range [0, 1].

        Reference:
            [1] https://github.com/QiuJueqin/fast-openISP/tree/master
        """
        return self.isp_pipeline(bayer_nbit)
