"""Image Signal Processing (ISP) pipeline converts RAW bayer images to RGB images.

This file contains the following common ISP pipelines:
    1. Simple ISP
    2. Invertible ISP
    3. OpenISP
    4. Gamma ISP and Mono ISP, the minimal ISPs of ``Sensor`` and ``MonoSensor``

``InvertibleISP``, ``MonoISP``, and ``GammaISP`` are the default ISPs of
``RGBSensor``, ``MonoSensor``, and ``Sensor`` in ``Camera``. Their
``from_raw_format`` takes the raw format from the sensor and the calibration
from the ``"isp"`` section of the sensor config (``load_isp_calibration``).

Reference:
    [1] Architectural Analysis of a Baseline ISP Pipeline. https://link.springer.com/chapter/10.1007/978-94-017-9987-4_2.
"""

import json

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
from .white_balance import WhiteBalance

# ISP calibration keys of a sensor config, in its "isp" section
CALIBRATION_KEYS = ("white_balance_d50", "color_matrix_d50", "gamma_param")


def load_isp_calibration(config_file):
    """Read the ISP calibration from a sensor config file.

    The calibration is the ``"isp"`` section. Older configs have the same keys
    (``CALIBRATION_KEYS``) at the top level, which are read instead.

    Args:
        config_file (str): Path to a JSON sensor config file.

    Returns:
        dict: Calibration, e.g. ``{"white_balance_d50": [...], "color_matrix_d50": [...]}``.
    """
    with open(config_file, "r") as f:
        config = json.load(f)
    if "isp" in config:
        return dict(config["isp"])
    return {key: config[key] for key in CALIBRATION_KEYS if key in config}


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
            WhiteBalance(method="gray_world"),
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

    ``unprocess()`` converts sRGB back to linear camera RGB for training data
    generation; ``reverse()`` goes all the way back to Bayer.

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
        white_level=None,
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
            white_level (float, optional): Raw value at full scale. Defaults to
                ``2**bit - 1``.
        """
        super().__init__()

        self.bit = bit
        self.black_level = black_level
        self.bayer_pattern = bayer_pattern
        self.white_balance = white_balance
        self.color_matrix = color_matrix
        self.gamma_param = gamma_param

        self.blc = BlackLevelCompensation(bit=bit, black_level=black_level, white_level=white_level)
        self.white_level = self.blc.white_level
        self.demosaic = Demosaic(bayer_pattern=bayer_pattern, method="malvar")
        self.wb = WhiteBalance(white_balance=white_balance, bayer_pattern=bayer_pattern)
        self.ccm = ColorCorrectionMatrix(ccm_matrix=color_matrix)
        self.gamma = GammaCorrection(gamma_param=gamma_param)

        self.isp = nn.Sequential(
            self.blc,
            self.demosaic,
            self.wb,
            self.ccm,
            self.gamma,
        )

    @classmethod
    def from_raw_format(cls, raw_format, calibration=None):
        """Create an InvertibleISP for a sensor's raw data.

        Args:
            raw_format: The sensor's ``raw_format``: black level, white level,
                and Bayer pattern.
            calibration (dict, optional): ISP calibration, see
                ``load_isp_calibration``. Missing keys use the defaults.

        Returns:
            InvertibleISP instance.

        Raises:
            ValueError: If the raw data has no Bayer pattern.
        """
        if raw_format.bayer_pattern is None:
            raise ValueError("InvertibleISP needs Bayer raw data; the raw format has no Bayer pattern.")
        calibration = calibration or {}
        return cls(
            bit=None,
            black_level=raw_format.black_level,
            white_level=raw_format.white_level,
            bayer_pattern=raw_format.bayer_pattern,
            white_balance=calibration.get("white_balance_d50", (2.0, 1.0, 1.8)),
            color_matrix=calibration.get("color_matrix_d50", None),
            gamma_param=calibration.get("gamma_param", 2.2),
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
        img = self.wb.reverse(img)
        bayer = self.demosaic.reverse(img)
        bayer = self.blc.reverse(bayer)
        return bayer

    def unprocess(self, image, in_type="rgb"):
        """Unprocess an image to unbalanced linear camera RGB.

        Args:
            image: Tensor of shape (B, 3, H, W), range [0, 1]
            in_type: Input image type, either "rgb" or "linear_rgb"

        Returns:
            image: Tensor of shape (B, 3, H, W), range [0, 1] in raw space
        """
        # Inverse gamma correction
        if in_type == "linear_rgb":
            pass
        elif in_type == "rgb":
            image = self.gamma.reverse(image)
        else:
            raise ValueError(f"Invalid input type: {in_type}")

        # Inverse color correction matrix
        image = self.ccm.reverse(image)

        # Inverse white balance
        image = self.wb.reverse(image)  # (B, 3, H, W), [0, 1]

        return image

    def sample_augmentation(self):
        """Randomly sample a set of augmentation parameters for ISP modules. Used for data augmentation during training."""
        self.gamma.sample_augmentation()
        self.ccm.sample_augmentation()
        self.wb.sample_augmentation()

    def reset_augmentation(self):
        """Reset parameters for ISP modules. Used for evaluation."""
        self.gamma.reset_augmentation()
        self.ccm.reset_augmentation()
        self.wb.reset_augmentation()


class GammaISP(nn.Module):
    """Gamma-only ISP, the ISP of the minimal ``Sensor``."""

    def __init__(self, gamma_param=2.2):
        """Initialize the gamma-only ISP.

        Args:
            gamma_param (float): Gamma parameter. Default 2.2.
        """
        super().__init__()
        self.gamma = GammaCorrection(gamma_param=gamma_param)

    @classmethod
    def from_raw_format(cls, raw_format, calibration=None):
        """Create a GammaISP for a sensor's raw data.

        Args:
            raw_format: The sensor's ``raw_format``. GammaISP has no black level
                compensation, so the raw data must be in [0, 1].
            calibration (dict, optional): ISP calibration, see
                ``load_isp_calibration``. Only ``gamma_param`` is used.

        Returns:
            GammaISP instance.

        Raises:
            ValueError: If the raw data is not in [0, 1].
        """
        if (raw_format.black_level, raw_format.white_level) != (0, 1.0):
            raise ValueError(
                "GammaISP needs raw data in [0, 1], got black level "
                f"{raw_format.black_level} and white level {raw_format.white_level}."
            )
        return cls(gamma_param=(calibration or {}).get("gamma_param", 2.2))

    def forward(self, img):
        """Apply gamma correction.

        Args:
            img: Linear image, shape (B, C, H, W), range [0, 1].

        Returns:
            img: Gamma-corrected image, shape (B, C, H, W), range [0, 1].
        """
        return self.gamma(img)

    def unprocess(self, img):
        """Inverse ISP: convert a gamma-corrected image back to linear space.

        Args:
            img: Tensor of shape (B, C, H, W), range [0, 1] in display space.

        Returns:
            img_linear: Tensor of shape (B, C, H, W), range [0, 1] in linear space.
        """
        return self.gamma.reverse(img)


class MonoISP(nn.Module):
    """Monochrome ISP: black level compensation and gamma, the ISP of ``MonoSensor``."""

    def __init__(self, bit=10, black_level=64, gamma_param=2.2, white_level=None):
        """Initialize the monochrome ISP.

        Args:
            bit (int): Bit depth of the input image. Default 10.
            black_level (float): Black level value to subtract. Default 64.
            gamma_param (float): Gamma parameter. Default 2.2.
            white_level (float, optional): Raw value at full scale. Defaults to
                ``2**bit - 1``.
        """
        super().__init__()
        self.blc = BlackLevelCompensation(bit, black_level, white_level=white_level)
        self.gamma = GammaCorrection(gamma_param=gamma_param)
        self.isp = nn.Sequential(self.blc, self.gamma)

    @classmethod
    def from_raw_format(cls, raw_format, calibration=None):
        """Create a MonoISP for a sensor's raw data.

        Args:
            raw_format: The sensor's ``raw_format``: black level and white level.
            calibration (dict, optional): ISP calibration, see
                ``load_isp_calibration``. Only ``gamma_param`` is used.

        Returns:
            MonoISP instance.
        """
        return cls(
            bit=None,
            black_level=raw_format.black_level,
            white_level=raw_format.white_level,
            gamma_param=(calibration or {}).get("gamma_param", 2.2),
        )

    def forward(self, img_nbit):
        """Run black level compensation and gamma correction.

        Args:
            img_nbit: Input tensor of shape [B, 1, H, W], data range [~black_level, 2^bit-1].

        Returns:
            img: Output tensor of shape [B, 1, H, W], data range [0, 1].
        """
        return self.isp(img_nbit)

    def unprocess(self, img):
        """Inverse ISP: convert a gamma-corrected image back to linear space.

        Only gamma is reversed; the black level applies to raw digital numbers.

        Args:
            img: Tensor of shape (B, C, H, W), range [0, 1] in display space.

        Returns:
            img_linear: Tensor of shape (B, C, H, W), range [0, 1] in linear space.
        """
        return self.gamma.reverse(img)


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
            LensShadingCorrection(shading_map=None, strength=0.0),  # no calibrated shading map
            # 2. Before demosaic, remove moiré pattern, denoise, and deblur
            AntiAliasingFilter(method=None),
            Denoise(method=None),
            # 3. Demosaic, process in rgb space
            Demosaic(bayer_pattern=bayer_pattern, method="bilinear"),
            WhiteBalance(method="gray_world"),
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
