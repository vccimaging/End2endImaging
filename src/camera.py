# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/singer-yang/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Camera contains a lens, a sensor, an ISP, and the 3A controllers, working as an image simulator in an end-to-end computational imaging pipeline."""

import math

import torch
import torch.nn.functional as F

from .isp import (
    ISO_ENCODINGS,
    GammaISP,
    InvertibleISP,
    MonoISP,
    Unprocess,
    bayer2rggb,
    input_channels,
    load_isp_calibration,
    pack_input,
    rggb2bayer,
)
from .isp.classical.white_balance import gray_world_gains
from .sensor import MonoSensor, RGBSensor, Sensor, load_sensor
from .sensor.cfa import check_pattern

# Default ISP of each sensor model, most specific first. A sensor model without
# an entry needs Camera(isp=...).
DEFAULT_ISPS = ((RGBSensor, InvertibleISP), (MonoSensor, MonoISP), (Sensor, GammaISP))


def default_isp(sensor, calibration=None):
    """Create the default ISP for a sensor, for its raw format.

    Args:
        sensor: Sensor whose raw data the ISP processes.
        calibration (dict, optional): ISP calibration, the ``"isp"`` section of a
            sensor config (``load_isp_calibration``). Defaults to None.

    Returns:
        nn.Module: ``InvertibleISP`` for ``RGBSensor``, ``MonoISP`` for
            ``MonoSensor``, ``GammaISP`` for the ideal ``Sensor``.

    Raises:
        ValueError: If the sensor model has no default ISP.
    """
    for sensor_cls, isp_cls in DEFAULT_ISPS:
        if isinstance(sensor, sensor_cls):
            return isp_cls.from_raw_format(sensor.raw_format, calibration)
    raise ValueError(f"No default ISP for {type(sensor).__name__}; pass Camera(isp=...).")


# ===========================================
# Renderer
# ===========================================
class Renderer:
    """Abstract base class for image simulation renderers.

    Defines the ``render(data_dict)`` interface shared by all concrete
    renderers (e.g. :class:`Camera`).

    Attributes:
        device (str): Compute device used for rendering.
    """

    def __init__(self, device=None):
        """Initialize the renderer.

        Args:
            device (str or None, optional): Compute device.  If ``None``,
                auto-selects CUDA when available. Defaults to ``None``.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

    def __call__(self, *args, **kwargs):
        """Alias for ``render()``."""
        return self.render(*args, **kwargs)

    def set_device(self, device):
        """Set the compute device.

        Args:
            device (str): Target device (e.g. ``'cpu'``, ``'cuda'``, ``'cuda:0'``).
        """
        self.device = device

    def move_to_device(self, data_dict):
        """Move all tensor values in a dictionary to the configured device.

        Args:
            data_dict (dict): Dictionary whose tensor values will be transferred.

        Returns:
            dict: The same dictionary with tensors moved in-place.
        """
        for key in data_dict:
            if isinstance(data_dict[key], torch.Tensor):
                data_dict[key] = data_dict[key].to(self.device)
        return data_dict

    def render(self, data_dict):
        """Render an image from the input data dictionary.

        Subclasses must override this method with their specific rendering
        pipeline.

        Args:
            data_dict (dict): Input data for rendering.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError


# ===========================================
# 3A controllers
# ===========================================
# 3A picks capture settings and never touches pixels. Camera applies them:
# AE to the sensor, AWB to the ISP, AF to the lens.
class AutoExposure:
    """Auto exposure (AE) controller.

    AE meters the sensor-plane illuminance and picks the exposure time and ISO
    that bring the mean raw signal to ``target``. The raw signal is linear in
    ``t * ISO``, so the solve is closed-form.

    The mode follows which settings are given:
        - neither: program. Shorten the exposure time at the lowest ISO; once
          it reaches its maximum, raise ISO.
        - ``iso``: ISO priority, picks the exposure time.
        - ``exposure_time``: shutter priority, picks the ISO.
        - both: manual, returned unchanged.

    Settings that hit their limits leave the image under- or overexposed, as
    in a real camera.
    """

    def __init__(self, target=0.113, exposure_time_range=(1 / 8000, 1 / 30), iso_range=(100, 25600)):
        """Initialize the controller.

        Args:
            target (float, optional): Mean metered raw signal, as a fraction of
                full scale. Defaults to 0.113, the reflected-light meter equation
                (K = 12.5, lens transmittance 0.9) under saturation-based ISO.
            exposure_time_range (tuple, optional): Shutter limits (min, max) [s].
                Defaults to ``(1/8000, 1/30)``; 1/30 s is a handheld limit.
            iso_range (tuple, optional): ISO limits (min, max). Defaults to
                ``(100, 25600)``.
        """
        self.target = target
        self.exposure_time_range = tuple(exposure_time_range)
        self.iso_range = tuple(iso_range)

    def __call__(self, irradiance, gain_per_lux_s, exposure_time=None, iso=None):
        """Pick the exposure time and ISO.

        Args:
            irradiance (torch.Tensor): Sensor-plane illuminance [lux], shape
                (B, C, H, W). Metered on the green channel (the ISO reference),
                or the channel mean for non-RGB input.
            gain_per_lux_s (float): Sensor sensitivity, normalized raw signal
                per lux*s at ISO 1 (``sensor.exposure_gain(1.0, 1.0)``).
            exposure_time (float or Tensor, optional): Fixed exposure time [s].
            iso (float or Tensor, optional): Fixed ISO.

        Returns:
            tuple: ``(exposure_time, iso)``, each (B,) or the given value.
        """
        if exposure_time is not None and iso is not None:
            return exposure_time, iso
        metered = irradiance[:, 1] if irradiance.shape[1] == 3 else irradiance.mean(dim=1)
        metered = metered.mean(dim=(-2, -1))  # (B,)
        product = self.target / (metered * gain_per_lux_s + 1e-12)  # t * ISO
        t_min, t_max = self.exposure_time_range
        iso_min, iso_max = self.iso_range
        if exposure_time is None and iso is None:
            exposure_time = (product / iso_min).clamp(t_min, t_max)
        if iso is None:
            iso = (product / exposure_time).clamp(iso_min, iso_max)
        else:
            exposure_time = (product / iso).clamp(t_min, t_max)
        return exposure_time, iso


class AutoWhiteBalance:
    """Auto white balance (AWB) controller.

    Methods:
        - ``"gray_world"``: gains that equalize the R, G, and B means, with the
          green gain fixed at 1 (``gray_world_gains`` in the ISP).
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
        else:
            gains = gray_world_gains(img, self.bayer_pattern)
        self.last_gains = gains.detach()
        return gains


class AutoFocus:
    """Auto focus (AF) controller.

    Only manual focus is modeled: a fixed focus distance. The lens has a single
    focus setting, so AF decides once per batch, not per sample. Camera applies
    it with ``lens.refocus``.
    """

    def __init__(self, foc_dist=None):
        """Initialize the controller.

        Args:
            foc_dist (float, optional): Focus distance [mm], in the lens's
                object-space convention (negative z for GeoLens, e.g. -10000
                focuses at 10 m). None keeps the lens's current focus.
                Defaults to None.
        """
        self.foc_dist = foc_dist

    def __call__(self):
        """Pick the focus distance.

        Returns:
            float or None: Focus distance [mm], or None to keep the current focus.
        """
        return self.foc_dist


# ===========================================
# Camera renderer
# ===========================================
class Camera(Renderer):
    """End-to-end camera model coupling an optical lens, an image sensor, and an ISP.

    The camera owns the lens, the sensor, the ISP, and the 3A controllers, and
    applies the settings 3A picks. Simulates the image-capture pipeline as
    separate stages:

    1. **Scene**: unprocess sRGB to linear camera RGB with ``unprocess``, a
       fixed-calibration inverse ISP. With a lux level, scale it to scene
       luminance [cd/m^2].
    2. **Optics**: auto focus sets the lens focus; PSF blur and relative
       illumination; with a lux level, lens throughput gives sensor-plane
       illuminance [lux].
    3. **3A**: auto exposure picks exposure time and ISO; auto white balance
       reports the gains removed by ``unprocess``.
    4. **Sensor**: exposure, saturation, Bayer sampling, noise, ADC.
    5. **Pack**: network inputs and targets, or the ISP to sRGB.

    Without a lux level (legacy mode), the linear image maps directly to the
    full raw range and ISO only sets the noise level.

    Attributes:
        lens: Optical lens object (``GeoLens``, ``HybridLens``, etc.).
        sensor: Image sensor object (``RGBSensor``, ``MonoSensor``, etc.).
        isp: ISP for the sensor's raw data, renders RGB output; training may
            augment it. By default the sensor model's ISP (``default_isp``),
            built from the sensor's raw format and the config's ``"isp"``
            calibration section.
        unprocess: Scene stage, sRGB to linear camera RGB (``Unprocess``). It
            copies the ISP's calibration at construction, so augmenting ``isp``
            does not change the scenes or the reported white balance gains.
        ri_map (torch.Tensor or None): Relative illumination map, shape (h, w),
            applied to the lens-rendered image. It spans the full sensor:
            ``ri_map[0, 0]`` is the top-left corner and ``ri_map[-1, -1]`` the
            bottom-right. ``None`` (default) disables it. For a GeoLens,
            ``ri = camera.lens.vignetting(); camera.ri_map = ri / ri.max()``
            gives mechanical vignetting.
        scene_key (float): Mean scene reflectance used to scale the scene to a lux level.
        lens_transmittance (float): Lens transmittance T.
        ae (AutoExposure): Auto exposure controller.
        awb (AutoWhiteBalance): Auto white balance controller, in manual mode
            with the gains ``unprocess`` removed.
        af (AutoFocus): Auto focus controller.
        iso_encoding (str): Network ISO channel encoding, "linear" or "log2".
    """

    def __init__(
        self,
        lens_file,
        sensor_file=None,
        lens_type="geolens",
        sensor_type="rgb",
        device=None,
        scene_key=0.18,
        lens_transmittance=0.9,
        ae=None,
        af=None,
        iso_encoding="linear",
        unprocess=None,
        sensor=None,
        isp=None,
    ):
        """Initialize a camera from lens and sensor configuration files.

        Args:
            lens_file (str): Path to the lens configuration file.  The
                accepted format depends on *lens_type*: JSON for all lens
                types; additionally ``.zmx`` / ``.seq`` for ``"geolens"``.
            sensor_file (str, optional): Path to a JSON sensor configuration
                file. Builds the sensor unless ``sensor`` is given, and gives the
                default ISP its calibration (the ``"isp"`` section).
            lens_type (str, optional): Lens model.  One of ``"geolens"``
                (default), ``"hybridlens"``, ``"defocuslens"``,
                ``"diffraclens"``.
            sensor_type (str, optional): Sensor model for ``sensor_file``, a key
                of ``src.sensor.SENSOR_TYPES``: ``"simple"``, ``"rgb"`` (default),
                or ``"mono"``.
            device (str or None, optional): Compute device.  Defaults to
                ``None`` (auto-selects GPU if available).
            scene_key (float, optional): Mean scene reflectance. With a lux level,
                the scene's green mean becomes ``scene_key * lux / pi`` [cd/m^2].
                Defaults to 0.18.
            lens_transmittance (float, optional): Lens transmittance. Defaults to 0.9.
            ae (dict or None, optional): Keyword arguments for
                [`AutoExposure`][src.camera.AutoExposure]
                (``target``, ``exposure_time_range``, ``iso_range``). Defaults to None.
            af (dict or None, optional): Keyword arguments for
                [`AutoFocus`][src.camera.AutoFocus]
                (``foc_dist``). Defaults to None, which keeps the lens focus.
            iso_encoding (str, optional): Network ISO channel, ``"linear"``
                (``iso / iso_scale``) or ``"log2"`` (``log2(iso / 100) / 8``, 0 at
                ISO 100 and 1 at ISO 25600). Defaults to ``"linear"``.
            unprocess (nn.Module, optional): Scene stage, sRGB (B, 3, H, W) to
                linear camera RGB. Defaults to ``Unprocess.from_isp(isp)``, the
                inverse of the ISP's calibrated gamma, color matrix, and white
                balance.
            sensor (Sensor, optional): Sensor to use instead of building one
                from ``sensor_file``. Defaults to None.
            isp (nn.Module, optional): ISP to use instead of the default for the
                sensor (``default_isp``). Defaults to None.

        Raises:
            NotImplementedError: If *lens_type* or *sensor_type* is not
                recognised.
            ValueError: If *iso_encoding* is not recognised, if neither
                ``sensor_file`` nor ``sensor`` is given, or if the sensor has no
                default ISP and no ``isp`` is given.

        Example:
            >>> cam = Camera(
            ...     lens_file="datasets/lenses/camera/ef50mm.json",
            ...     sensor_file="test.json",
            ...     lens_type="geolens",
            ...     sensor_type="rgb",
            ... )
        """
        super().__init__(device=device)

        # Sensor, then the ISP for its raw format. The ISP's calibration is its
        # own section of the sensor config.
        if sensor is None:
            if sensor_file is None:
                raise ValueError("Camera needs sensor_file or sensor.")
            sensor = load_sensor(sensor_file, sensor_type)
        if isp is None:
            calibration = load_isp_calibration(sensor_file) if sensor_file is not None else None
            isp = default_isp(sensor, calibration)
        if unprocess is None:
            unprocess = Unprocess.from_isp(isp)
        # Use the device Renderer resolved, so None (auto) puts every part on the same device
        device = self.device
        self.sensor = sensor.to(device)
        self.isp = isp.to(device)
        self.unprocess = unprocess.to(device)

        # Lens
        if lens_type == "geolens":
            from .deeplens import GeoLens

            self.lens = GeoLens(lens_file, device=device)
        elif lens_type == "hybridlens":
            from .deeplens import HybridLens

            self.lens = HybridLens(lens_file, device=device)
        elif lens_type == "defocuslens":
            from .deeplens import DefocusLens

            self.lens = DefocusLens(lens_file, device=device)
        elif lens_type == "diffraclens":
            from .deeplens import DiffractiveLens

            self.lens = DiffractiveLens(lens_file, device=device)
        else:
            raise NotImplementedError(f"Unsupported lens type: {lens_type}")
        self.set_sensor(res=self.sensor.res, size=self.sensor.size)

        # Relative illumination slot, see `apply_relative_illumination`
        self.ri_map = None

        # Physical capture and 3A
        self.scene_key = scene_key
        self.lens_transmittance = lens_transmittance
        self.ae = AutoExposure(**(ae or {}))
        self.awb = AutoWhiteBalance(method="manual")
        self.af = AutoFocus(**(af or {}))
        self._foc_dist = None  # focus distance last applied to the lens
        self.auto_focus()
        if iso_encoding not in ISO_ENCODINGS:
            raise ValueError(f"Unknown iso_encoding: {iso_encoding}")
        self.iso_encoding = iso_encoding

    def __call__(self, data_dict):
        """Alias for ``render()``."""
        return self.render(data_dict)

    def render(self, data_dict, render_mode="psf_patch", output_type="rggbif"):
        """Simulate camera-captured images with lens aberrations and sensor noise.

        This method performs the complete imaging pipeline: converts input to linear RGB,
        applies lens aberrations, converts to Bayer format, adds sensor noise, and prepares
        output for network training or testing.

        Args:
            data_dict (dict): Dictionary containing essential imaging parameters:
                - "img": sRGB image (torch.Tensor), shape (B, 3, H, W), range [0, 1]
                - "field_center": Normalized sensor position of each image center (x right,
                  y up), shape (B, 2), range [-1, 1] over the sensor's half-width / half-height
                - "depth": Depth map [mm], positive (torch.Tensor), required for "psf_patch_depth_interp"
                - "lux" (optional): Scene illuminance [lux], shape (B,). Enables physical
                  capture: the scene mean is set by the lux level, and 3A picks the
                  capture settings. Without it, legacy mode.
                - "iso": ISO, shape (B,). Required in legacy mode. With "lux", an
                  optional override; auto exposure picks it otherwise.
                - "exposure_time" (optional): Exposure time [s], shape (B,). With "lux",
                  an optional override. Settings picked by 3A ("exposure_time", "iso",
                  "wb_gains") are written back to data_dict.
                - "fnum" (optional): F-number override. Defaults to ``lens.fnum``.
            render_mode (str): Rendering method for lens aberration simulation. Options:
                - "psf_patch": Per-patch PSF convolution (default)
                - "psf_map": Spatially-varying PSF map convolution
                - "ray_tracing": Full ray tracing simulation (GeoLens)
                - "psf_patch_depth_interp": PSF patch with depth interpolation
            output_type (str): Output format type. Defaults to "rggbif".

        Returns:
            tuple: (data_lq, data_gt)
                - data_lq: Low-quality network input with degradations
                - data_gt: Ground-truth data for training

        References:
            [1] "Unprocessing Images for Learned Raw Denoising", CVPR 2018.
            [2] "Optical Aberration Correction in Postprocessing using Imaging Simulation", SIGGRAPH 2021.
            [3] "Efficient Depth- and Spatially-Varying Image Simulation for Defocus Deblur", ICCV Workshop 2025.
        """
        data_dict = self.move_to_device(data_dict)
        sensor = self.sensor
        physical = "lux" in data_dict

        # -----------------------------------------------
        # Step 1: Scene. sRGB -> linear camera RGB; with lux, luminance [cd/m^2]
        # -----------------------------------------------
        scene = self.scene(data_dict["img"], data_dict.get("lux"))

        # -----------------------------------------------
        # Step 2: Optics. AF, then PSF and relative illumination on the degraded
        # image; with lux, lens throughput gives sensor-plane illuminance [lux]
        # -----------------------------------------------
        self.auto_focus()
        if render_mode == "psf_patch":
            # Each image in the batch can have a different PSF
            img_lq_ls = []
            for b in range(scene.shape[0]):
                img_b = scene[b, ...].unsqueeze(0)
                patch_center = data_dict["field_center"][b, ...]
                img_lq_b = self.lens.render(
                    img_b, method="psf_patch", patch_center=patch_center
                )
                img_lq_ls.append(img_lq_b)
            img_lq = torch.cat(img_lq_ls, dim=0)

        elif render_mode == "psf_map":
            img_lq = self.lens.render(scene, method="psf_map")

        elif render_mode == "ray_tracing":
            img_lq = self.lens.render(scene, method="ray_tracing")

        elif render_mode == "psf_patch_depth_interp":
            img_lq_ls = []
            for b in range(scene.shape[0]):
                img_b = scene[b, ...].unsqueeze(0)
                patch_center = data_dict["field_center"][b, ...]  # shape (2,), as render_rgbd expects
                depth = data_dict["depth"][b, ...].unsqueeze(0)
                img_lq_b = self.lens.render_rgbd(
                    img_b, depth, method="psf_patch", patch_center=patch_center
                )
                img_lq_ls.append(img_lq_b)
            img_lq = torch.cat(img_lq_ls, dim=0)

        else:
            raise NotImplementedError(f"Invalid render mode: {render_mode}")

        patch_modes = ("psf_patch", "psf_patch_depth_interp")
        field_center = data_dict["field_center"] if render_mode in patch_modes else None
        img_lq = self.apply_relative_illumination(img_lq, field_center)
        img_gt = scene  # ideal optics: no PSF, no relative illumination
        if physical:
            throughput = self.lens_throughput(data_dict.get("fnum"))
            throughput = torch.as_tensor(throughput, dtype=scene.dtype, device=scene.device)
            img_lq = img_lq * throughput.reshape(-1, 1, 1, 1)
            img_gt = img_gt * throughput.reshape(-1, 1, 1, 1)

        # -----------------------------------------------
        # Step 3: 3A. Capture settings from the ideal-optics illuminance, so
        # metering matches the on-axis ISO 12232 calibration
        # -----------------------------------------------
        if physical:
            self.three_a(img_gt, data_dict)
        iso = data_dict["iso"]

        # -----------------------------------------------
        # Step 4: Sensor. Raw Bayer capture; the ground truth is noise-free
        # -----------------------------------------------
        if physical:
            exposure_time = data_dict["exposure_time"]
            bayer_lq = sensor.capture(img_lq, exposure_time, iso)
            bayer_gt = sensor.capture(img_gt, exposure_time, iso, noise=False)
        else:
            # Legacy: linear [0, 1] maps to the full raw range
            bayer_gt = sensor.capture_normalized(img_gt, iso, noise=False)
            bayer_lq = sensor.capture_normalized(img_lq, iso)

        # -----------------------------------------------
        # Step 5: Pack output for network training
        # -----------------------------------------------
        data_lq, data_gt = self.pack_output(
            bayer_lq=bayer_lq,
            bayer_gt=bayer_gt,
            data_dict=data_dict,
            output_type=output_type,
        )
        return data_lq, data_gt

    def scene(self, img, lux=None):
        """Scene stage: sRGB -> linear camera RGB, optionally scaled to a lux level.

        With ``lux``, the image is rescaled so its green-channel mean equals the
        luminance of an average scene, ``scene_key * lux / pi`` [cd/m^2]. Only the
        lux level sets scene brightness; the source photo's own exposure is dropped.

        Args:
            img (torch.Tensor): sRGB image, shape (B, 3, H, W), range [0, 1].
            lux (float or torch.Tensor, optional): Scene illuminance [lux], scalar
                or (B,). None keeps the relative linear image.

        Returns:
            torch.Tensor: Linear camera RGB, or luminance [cd/m^2] with ``lux``,
                shape (B, C, H, W).
        """
        scene = self.unprocess(img)
        if lux is None:
            return scene
        lux = torch.as_tensor(lux, dtype=scene.dtype, device=scene.device).reshape(-1, 1, 1, 1)
        green = scene[:, 1:2] if scene.shape[1] == 3 else scene
        mean = green.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        return scene / mean * (self.scene_key * lux / math.pi)

    def lens_throughput(self, fnum=None):
        """Optics: sensor-plane illuminance per scene luminance, ``pi * T / (4 N^2)``.

        On-axis camera equation; off-axis falloff is the relative illumination map.

        Args:
            fnum (float or torch.Tensor, optional): F-number override, scalar or (B,).
                Defaults to ``lens.fnum``.

        Returns:
            Throughput [lux / (cd/m^2)], scalar or (B,).

        Raises:
            ValueError: If no F-number is given and the lens has none.
        """
        fnum = getattr(self.lens, "fnum", None) if fnum is None else fnum
        if fnum is None:
            raise ValueError("Lens has no fnum; pass data_dict['fnum'].")
        return math.pi * self.lens_transmittance / (4 * fnum**2)

    def three_a(self, irradiance, data_dict):
        """3A: choose the capture settings and record them in ``data_dict``.

        - AE: exposure time and ISO. Overrides in ``data_dict`` select the mode,
          see [`AutoExposure`][src.camera.AutoExposure].
        - AWB: oracle gains, the white balance that ``unprocess`` removed
          (``unprocess.white_balance``, the ISP's calibrated gains).
        - AF: runs before the optics, see :meth:`auto_focus`.

        Args:
            irradiance (torch.Tensor): Sensor-plane illuminance [lux], shape (B, C, H, W).
            data_dict (dict): Updated in place with "exposure_time", "iso" and,
                for sensors with white balance, "wb_gains" (B, 3).
        """
        data_dict["exposure_time"], data_dict["iso"] = self.ae(
            irradiance,
            self.sensor.exposure_gain(1.0, 1.0),
            exposure_time=data_dict.get("exposure_time"),
            iso=data_dict.get("iso"),
        )
        wb_gains = getattr(self.unprocess, "white_balance", None)
        if wb_gains is not None:
            data_dict["wb_gains"] = self.awb(irradiance, gains=wb_gains)

    def auto_focus(self):
        """AF: refocus the lens when the focus distance picked by ``af`` changes.

        Runs at construction and before the optics in each render; the lens is
        only refocused when the distance differs from the last one applied.
        """
        foc_dist = self.af()
        if foc_dist is not None and foc_dist != self._foc_dist:
            self.lens.refocus(foc_dist=foc_dist)
            self._foc_dist = foc_dist

    def set_sensor(self, res=None, size=None):
        """Set the sensor resolution and size; the lens follows.

        The sensor holds the geometry, and the lens gets a copy for PSF and ray
        tracing. Change it only here, so the two stay equal.

        Args:
            res (tuple, optional): Pixel resolution (W, H). Defaults to the
                current resolution.
            size (tuple, optional): Physical size (W, H) [mm], with the aspect
                ratio of ``res``. Defaults to keeping the sensor diagonal, as
                ``lens.set_sensor_res`` does.
        """
        res = tuple(res) if res is not None else tuple(self.sensor.res)
        if size is None:
            self.lens.set_sensor_res(sensor_res=res)
        else:
            self.lens.set_sensor(sensor_size=tuple(size), sensor_res=res)
        self.sensor.size = tuple(self.lens.sensor_size)
        self.sensor.res = res

    def apply_relative_illumination(self, img, field_center=None):
        """Scale a lens-rendered image by the relative illumination map ``ri_map``.

        Samples ``ri_map`` at each pixel's position on the sensor. The image is
        assumed to be at sensor pixel pitch.

        Args:
            img (torch.Tensor): Rendered image, shape (B, C, H, W).
            field_center (torch.Tensor or None): Normalized sensor position of each
                image center (x right, y up, range [-1, 1]), shape (B, 2). ``None``
                means the image covers the full sensor.

        Returns:
            torch.Tensor: Image with relative illumination applied, shape (B, C, H, W).
        """
        if self.ri_map is None:
            return img
        B, _, H, W = img.shape
        # grid_sample coordinates: [-1, 1] over the full sensor, y down
        flip_y = torch.tensor([1.0, -1.0], device=img.device, dtype=img.dtype)
        grid = self.sensor_coords(B, H, W, field_center, device=img.device, dtype=img.dtype) * flip_y
        ri_map = self.ri_map.to(img).reshape(1, 1, *self.ri_map.shape[-2:]).expand(B, -1, -1, -1)
        ri = F.grid_sample(ri_map, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return img * ri

    def sensor_coords(self, B, H, W, field_center=None, stride=1, device=None, dtype=None):
        """Normalized sensor position of each image pixel.

        Args:
            B (int): Batch size.
            H (int): Image height [pixels].
            W (int): Image width [pixels].
            field_center (torch.Tensor or None): Normalized sensor position of each
                image center, shape (B, 2). ``None`` centers the image on the sensor.
            stride (int, optional): Sensor pixels per image pixel, e.g. 2 for packed
                RGGB. Defaults to 1.
            device: Output device.
            dtype: Output dtype.

        Returns:
            torch.Tensor: Coordinates (x right, y up), range [-1, 1] over the
                sensor's half-width / half-height, shape (B, H, W, 2).
        """
        sensor_w, sensor_h = self.sensor.res
        x = (torch.arange(W, device=device, dtype=dtype) - (W - 1) / 2) * 2 * stride / sensor_w
        y = -(torch.arange(H, device=device, dtype=dtype) - (H - 1) / 2) * 2 * stride / sensor_h
        coords = torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1).expand(B, H, W, 2)
        if field_center is not None:
            coords = coords + field_center.to(device=device, dtype=dtype).reshape(-1, 1, 1, 2)
        return coords

    @staticmethod
    def output_channels(output_type):
        """Return ``(in_channels, target_channels)`` required for an ``output_type``.

        Useful to validate ``network.in_chan`` / ``out_chan`` against the
        packing layout produced by :meth:`pack_output` before model construction.
        The layouts are defined by the neural ISP (``isp.input_channels``).

        Args:
            output_type (str): One of ``"rgb"``, ``"rggbi"``, ``"rggbif"``.

        Returns:
            tuple[int, int]: ``(input_channels, target_channels)``.

        Raises:
            ValueError: If ``output_type`` is unknown.
        """
        return input_channels(output_type)

    def field_map(self, B, H, W, field_center, stride=1, device=None, dtype=None):
        """Radial image height of each image pixel, for the network's field channel.

        Args:
            B (int): Batch size.
            H (int): Image height [pixels].
            W (int): Image width [pixels].
            field_center (torch.Tensor or None): Normalized sensor position of each
                image center, shape (B, 2). ``None`` centers the image on the sensor.
            stride (int, optional): Sensor pixels per image pixel, e.g. 2 for packed
                RGGB. Defaults to 1.
            device: Output device.
            dtype: Output dtype.

        Returns:
            torch.Tensor: Radial image height on the physical sensor over the
                sensor half-diagonal (0 on axis, 1 at the corners), shape (B, H, W).
        """
        xy = self.sensor_coords(B, H, W, field_center, stride=stride, device=device, dtype=dtype)
        half_w, half_h = self.sensor.size[0] / 2, self.sensor.size[1] / 2
        return torch.hypot(xy[..., 0] * half_w, xy[..., 1] * half_h) / math.hypot(half_w, half_h)

    def pack_output(self, bayer_lq, bayer_gt, data_dict, output_type="rggbi"):
        """Pack Bayer data into network-ready inputs and targets.

        Args:
            bayer_lq (torch.Tensor): Noisy Bayer image, shape ``(B, 1, H, W)``,
                range ``[~black_level, 2**bit - 1]``.
            bayer_gt (torch.Tensor): Clean Bayer image, shape ``(B, 1, H, W)``,
                range ``[~black_level, 2**bit - 1]``.
            data_dict (dict): Per-sample metadata. Required keys by ``output_type``:
                - ``"rgb"``: none.
                - ``"rggbi"``: ``"iso"`` (B,); optional ``"iso_scale"`` (default 1000,
                  used by the linear ISO encoding).
                - ``"rggbif"``: ``"iso"`` (B,), ``"field_center"`` (B, 2); optional ``"iso_scale"``.
            output_type (str): One of ``"rgb"``, ``"rggbi"``, ``"rggbif"``. The field
                channel of ``"rggbif"`` is each pixel's radial image height divided
                by the sensor half-diagonal: 0 on axis, 1 at the corners.

        Returns:
            tuple: ``(data_lq, data_gt)``.
                - For ``"rgb"``: shape ``(B, 3, H, W)``.
                - For ``"rggbi"`` / ``"rggbif"``: shape ``(B, C, H/2, W/2)`` where
                  ``C = 5`` or ``6`` for ``data_lq`` and ``C = 4`` for ``data_gt``.

        Raises:
            ValueError: If ``output_type`` packs RGGB and the sensor has no Bayer
                color filter array (``sensor_type`` ``"mono"`` or ``"simple"``).
        """
        sensor = self.sensor
        device = bayer_lq.device

        if output_type == "rgb":
            rgb_gt = self.isp(bayer_gt)
            rgb_lq = self.isp(bayer_lq)
            return rgb_lq, rgb_gt
        self._require_bayer_sensor(f'output_type="{output_type}"', 'Use output_type="rgb" instead.')

        if output_type not in ("rggbi", "rggbif"):
            raise NotImplementedError(f"Invalid output type: {output_type}")

        # The network input format belongs to the neural ISP (isp.pack_input); the
        # camera supplies the raw data, the ISO, and the field from the sensor geometry
        field = None
        if output_type == "rggbif":
            B, _, H, W = bayer_lq.shape
            field = self.field_map(
                B, H // 2, W // 2, data_dict["field_center"], stride=2, device=device, dtype=bayer_lq.dtype
            )
        fmt = sensor.raw_format
        data_lq = pack_input(
            bayer_lq,
            fmt,
            data_dict["iso"],
            field,
            input_format=output_type,
            iso_encoding=self.iso_encoding,
            iso_scale=data_dict.get("iso_scale", 1000),
        )
        rggb_gt = bayer2rggb(bayer_gt, fmt.black_level, fmt.white_level)  # (B, 4, H/2, W/2), [0, 1]
        return data_lq, rggb_gt

    def raw2rgb(self, raw, in_type="rggb"):
        """Run the ISP on raw data, e.g. network outputs in packed RGGB format.

        Args:
            raw (torch.Tensor): Packed RGGB ``(B, 4, H/2, W/2)``, range ``[0, 1]``, or
                Bayer ``(B, 1, H, W)``, range ``[~black_level, 2**bit - 1]``.
            in_type (str): ``"rggb"`` or ``"bayer"``. Defaults to ``"rggb"``.

        Returns:
            torch.Tensor: RGB image, shape ``(B, 3, H, W)``, range ``[0, 1]``.

        Raises:
            ValueError: If ``in_type`` is unknown, or is ``"rggb"`` for a sensor
                without a Bayer color filter array.
        """
        if in_type == "rggb":
            self._require_bayer_sensor('in_type="rggb"', 'Pass raw data with in_type="bayer" instead.')
            fmt = self.sensor.raw_format
            raw = rggb2bayer(raw, fmt.black_level, fmt.white_level)
        elif in_type != "bayer":
            raise ValueError(f"Invalid input type: {in_type}")
        return self.isp(raw)

    def _require_bayer_sensor(self, what, hint):
        """Raise if the sensor has no Bayer color filter array to pack RGGB from.

        Args:
            what (str): The option that needs RGGB packing, for the error message.
            hint (str): What to use instead, for the error message.

        Raises:
            ValueError: If the sensor cannot pack Bayer raw data into RGGB.
        """
        if self.sensor.raw_format.bayer_pattern is None:
            raise ValueError(
                f"{what} packs Bayer raw data into RGGB, which needs a Bayer sensor "
                f'(sensor_type="rgb"); {type(self.sensor).__name__} has none. {hint}'
            )
