"""Auto exposure (AE) controller.

AE decides capture settings and never touches pixels. It meters the
sensor-plane illuminance and picks the exposure time and ISO that bring the
mean raw signal to ``target``. The raw signal is linear in ``t * ISO``, so the
solve is closed-form.
"""


class AutoExposure:
    """Auto exposure controller.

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
