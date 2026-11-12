"""Calibrated noise profiles: raw noise statistics measured on a camera, without a pixel model.

A noise profile gives the noise of the raw data [DN] as a function of the
clean signal ``S`` [DN above the black level] and the analog ISO, as measured
from raw files (photon transfer curves, flat and dark frames, or a fitted
model). The sensor adds it in place of its pixel noise model
(``Sensor(noise_profile=...)`` or the ``"noise_profile"`` config section).

Forms:

- ``PoissonGaussianProfile``: variance ``a * S + b`` per calibrated ISO, the
  Poisson-Gaussian model (Foi et al. 2008). The DNG and Android
  ``NoiseProfile`` (S, O) pairs are this model in normalized units.
- ``TabulatedProfile``: noise std measured at a list of signal levels per
  calibrated ISO, such as a photon transfer curve, or a fitted function sampled
  at those levels.
- ``FunctionProfile``: any function ``std(S, iso)`` [DN], in code.

ISO, analog gain, and digital gain: ISO is the total gain, analog gain
``g_a`` times digital gain ``g_d`` (``Sensor.gains``). A profile describes the
readout through the analog gain and the ADC, so it is evaluated at the analog
ISO ``iso_base * g_a``; the sensor applies the digital gain to the digital
numbers afterwards, as in its pixel model. Calibrate the analog ISOs: from base
ISO up to the highest analog gain. Between calibrated ISOs the variance is
interpolated linearly in ISO. Outside them a calibrated profile raises an
error, since it cannot tell how analog gain scales its read noise.

Reference:
    [1] A. Foi et al., "Practical Poissonian-Gaussian noise modeling and fitting
        for single-image raw-data." IEEE TIP 2008.
    [2] Adobe DNG specification 1.4, NoiseProfile tag.
"""

import json

import torch

PROFILE_MODELS = ("poisson_gaussian", "table")
PROFILE_UNITS = ("dn", "normalized")
SAMPLING = ("poisson", "gaussian")


class NoiseProfile:
    """Calibrated raw noise: variance [DN^2] as a function of signal [DN] and ISO.

    Subclasses implement :meth:`variance`; :meth:`sample` draws Gaussian noise
    with that variance. Noise is added with a straight-through gradient, so the
    noisy raw is differentiable in the signal with gradient 1.
    """

    def variance(self, signal, iso):
        """Noise variance of the raw data at the ADC.

        Args:
            signal (Tensor): Clean signal above the black level [DN], shape (B, C, H, W).
            iso (Tensor): Analog ISO, ``iso_base * g_a``, shape (B,).

        Returns:
            Tensor: Variance [DN^2], shape of ``signal``.
        """
        raise NotImplementedError

    def sample(self, signal, iso):
        """Add noise to the clean signal.

        Args:
            signal (Tensor): Clean signal above the black level [DN], shape (B, C, H, W).
            iso (Tensor): Analog ISO, ``iso_base * g_a``, shape (B,).

        Returns:
            Tensor: Noisy signal above the black level [DN], shape of ``signal``.
        """
        std = self.variance(signal.detach(), iso).clamp(min=0.0).sqrt()
        return signal + torch.randn_like(signal) * std


class _CalibratedISOs(NoiseProfile):
    """A profile calibrated at a list of analog ISOs, interpolated between them."""

    ISO_RTOL = 1e-6  # tolerance at the ends of the calibrated range

    def __init__(self, iso):
        iso = [float(v) for v in iso]
        if not iso:
            raise ValueError("A noise profile needs at least one calibrated ISO.")
        if any(v <= 0 for v in iso) or any(b <= a for a, b in zip(iso, iso[1:])):
            raise ValueError(f"Calibrated ISOs must be positive and increasing, got {iso}.")
        self.iso = iso

    def _iso_weights(self, iso, ref):
        """Interpolation weights between the calibrated ISOs.

        Args:
            iso (Tensor): Analog ISO, shape (B,).
            ref (Tensor): A tensor with the target device and dtype.

        Returns:
            tuple: ``(i0, i1, w)``, each shape (B,): the variance at ``iso`` is
            ``(1 - w) var_i0 + w var_i1``.

        Raises:
            ValueError: If an ISO is outside the calibrated range.
        """
        lo, hi = self.iso[0], self.iso[-1]
        outside = (iso < lo * (1 - self.ISO_RTOL)) | (iso > hi * (1 + self.ISO_RTOL))
        if outside.any():
            bad = sorted({round(v, 3) for v in iso[outside].tolist()})
            raise ValueError(
                f"Analog ISO {bad} is outside the noise profile's calibrated ISOs [{lo:g}, {hi:g}]. "
                "A profile cannot tell how analog gain scales its read noise: calibrate that ISO, "
                "or set the sensor's analog_gain_max so that the extra gain is digital."
            )
        nodes = torch.tensor(self.iso, device=ref.device, dtype=ref.dtype)
        iso = iso.to(device=ref.device, dtype=ref.dtype).clamp(nodes[0], nodes[-1])
        if len(self.iso) == 1:
            zeros = torch.zeros(iso.shape, dtype=torch.long, device=ref.device)
            return zeros, zeros, torch.zeros_like(iso)
        i1 = torch.searchsorted(nodes, iso, right=True).clamp(1, len(self.iso) - 1)
        i0 = i1 - 1
        w = (iso - nodes[i0]) / (nodes[i1] - nodes[i0])
        return i0, i1, w


class PoissonGaussianProfile(_CalibratedISOs):
    """Poisson-Gaussian noise: variance ``a * S + b`` [DN^2] at each calibrated analog ISO.

    ``a`` [DN] is the shot noise slope: the system gain in DN per electron, as
    fitted from the photon transfer curve. ``b`` [DN^2] is the variance at zero
    signal: read noise (``b = read_noise_std^2``), plus any offset of the fit.

    With ``sampling="poisson"`` the signal-dependent part is Poisson,
    ``a * Poisson(S / a)``, which stays exact at low photon counts, plus
    Gaussian noise of variance ``b``; that needs ``b >= 0``. With
    ``sampling="gaussian"`` the noise is Gaussian with variance
    ``max(a * S + b, 0)``, which also accepts the negative ``b`` some fits give.

    Attributes:
        iso (list): Calibrated analog ISOs, increasing.
        a (list): Shot noise slope at each ISO [DN].
        b (list): Variance at zero signal at each ISO [DN^2].
        sampling (str): ``"poisson"`` or ``"gaussian"``.

    Example:
        >>> # Illustrative values, not a measured camera
        >>> profile = PoissonGaussianProfile(iso=[100, 800], a=[0.3, 2.4], b=[9.0, 40.0])
    """

    def __init__(self, iso, a, b, sampling="poisson"):
        """Initialize a Poisson-Gaussian profile.

        Args:
            iso (list): Calibrated analog ISOs, increasing.
            a (list): Shot noise slope at each ISO [DN], ``>= 0``.
            b (list): Variance at zero signal at each ISO [DN^2].
            sampling (str, optional): ``"poisson"`` or ``"gaussian"``.
                Defaults to ``"poisson"``.

        Raises:
            ValueError: If the lists differ in length, the ISOs are not
                increasing, ``a`` is negative, ``sampling`` is unknown, or ``b``
                is negative with Poisson sampling.
        """
        super().__init__(iso)
        a, b = [float(v) for v in a], [float(v) for v in b]
        if not len(a) == len(b) == len(self.iso):
            raise ValueError(f"iso, a, and b need one value per ISO, got {len(self.iso)}, {len(a)}, {len(b)}.")
        if any(v < 0 for v in a):
            raise ValueError(f"The shot noise slope a must be non-negative, got {a}.")
        if sampling not in SAMPLING:
            raise ValueError(f"Unknown sampling: {sampling}; one of {SAMPLING}")
        if sampling == "poisson" and any(v < 0 for v in b):
            raise ValueError(
                f"b is negative ({b}), which Poisson sampling cannot represent; use "
                'sampling="gaussian", which clamps the variance a * S + b at zero.'
            )
        self.a, self.b, self.sampling = a, b, sampling

    def coefficients(self, iso, ref):
        """Shot slope and zero-signal variance at each ISO.

        Args:
            iso (Tensor): Analog ISO, shape (B,).
            ref (Tensor): A tensor with the target device and dtype.

        Returns:
            tuple: ``(a, b)``, each shape (B, 1, 1, 1): ``var = a * S + b``.
        """
        i0, i1, w = self._iso_weights(iso, ref)
        a_nodes = torch.tensor(self.a, device=ref.device, dtype=ref.dtype)
        b_nodes = torch.tensor(self.b, device=ref.device, dtype=ref.dtype)
        a = (1 - w) * a_nodes[i0] + w * a_nodes[i1]
        b = (1 - w) * b_nodes[i0] + w * b_nodes[i1]
        return a.reshape(-1, 1, 1, 1), b.reshape(-1, 1, 1, 1)

    def variance(self, signal, iso):
        """Noise variance ``a * S + b`` [DN^2], shape of ``signal``."""
        a, b = self.coefficients(iso, signal)
        return a * signal + b

    def sample(self, signal, iso):
        """Add Poisson-Gaussian noise to the clean signal [DN], with a straight-through gradient."""
        if self.sampling == "gaussian":
            return super().sample(signal, iso)
        a, b = self.coefficients(iso, signal)
        clean = signal.detach().clamp(min=0.0)
        a_safe = torch.where(a > 0, a, torch.ones_like(a))
        shot = torch.where(a > 0, a * torch.poisson(clean / a_safe), clean)
        noisy = shot + torch.randn_like(clean) * b.sqrt()
        return signal + (noisy - clean)


class TabulatedProfile(_CalibratedISOs):
    """Noise std measured at a list of signal levels, at each calibrated analog ISO.

    Between levels the variance is interpolated linearly in the signal, which
    is exact for Poisson-Gaussian noise; outside them it is held at the first or
    last level, so give levels from 0 to the white level. The noise is Gaussian.

    Attributes:
        iso (list): Calibrated analog ISOs, increasing.
        signal (list): Signal levels above the black level [DN], increasing.
        std (list): Noise std [DN], one list per ISO, one value per level.

    Example:
        >>> # Illustrative values, not a measured camera
        >>> profile = TabulatedProfile(
        ...     iso=[100, 800], signal=[0, 1000, 16000], std=[[3, 17, 70], [7, 49, 196]]
        ... )
    """

    def __init__(self, iso, signal, std):
        """Initialize a tabulated profile.

        Args:
            iso (list): Calibrated analog ISOs, increasing.
            signal (list): Signal levels above the black level [DN], increasing.
            std (list): Noise std [DN], shape (number of ISOs, number of levels).

        Raises:
            ValueError: If the levels are not increasing, the table shape does
                not match, or a std is negative.
        """
        super().__init__(iso)
        signal = [float(v) for v in signal]
        std = [[float(v) for v in row] for row in std]
        if not signal or any(b <= a for a, b in zip(signal, signal[1:])):
            raise ValueError(f"Signal levels must be increasing, got {signal}.")
        if len(std) != len(self.iso) or any(len(row) != len(signal) for row in std):
            raise ValueError(
                f"std needs one row per ISO ({len(self.iso)}) and one value per signal level ({len(signal)})."
            )
        if any(v < 0 for row in std for v in row):
            raise ValueError("Noise std must be non-negative.")
        self.signal, self.std = signal, std

    def variance(self, signal, iso):
        """Noise variance [DN^2], interpolated in signal and ISO, shape of ``signal``."""
        i0, i1, w = self._iso_weights(iso, signal)
        levels = torch.tensor(self.signal, device=signal.device, dtype=signal.dtype)
        table = torch.tensor(self.std, device=signal.device, dtype=signal.dtype) ** 2  # (N_iso, N_levels)
        s = signal.reshape(signal.shape[0], -1).clamp(levels[0], levels[-1])  # (B, M)
        if len(self.signal) == 1:
            var0, var1 = table[i0, :1].expand_as(s), table[i1, :1].expand_as(s)
        else:
            j1 = torch.searchsorted(levels, s.contiguous(), right=True).clamp(1, len(self.signal) - 1)
            j0 = j1 - 1
            t = (s - levels[j0]) / (levels[j1] - levels[j0])

            def interp(rows):
                return torch.lerp(rows.gather(1, j0), rows.gather(1, j1), t)

            var0, var1 = interp(table[i0]), interp(table[i1])
        w = w.reshape(-1, 1)
        return ((1 - w) * var0 + w * var1).reshape(signal.shape)


class FunctionProfile(NoiseProfile):
    """Noise std from a function, such as a fitted model: ``std = fn(signal, iso)`` [DN].

    The function sets the ISO dependence itself, over the analog ISOs: the
    sensor calls it with the analog ISO and applies digital gain afterwards. The
    noise is Gaussian.

    Example:
        >>> # Illustrative: std linear in the signal, scaling with ISO
        >>> profile = FunctionProfile(lambda s, iso: (0.01 * s + 2.0) * (iso / 100) ** 0.5)
    """

    def __init__(self, fn):
        """Initialize a function profile.

        Args:
            fn (callable): ``fn(signal, iso) -> std``. ``signal`` [DN above the
                black level] has shape (B, C, H, W) and ``iso``, the analog ISO,
                shape (B, 1, 1, 1); the std [DN] broadcasts to the signal's shape.
        """
        if not callable(fn):
            raise TypeError(f"FunctionProfile needs a callable, got {type(fn).__name__}.")
        self.fn = fn

    def variance(self, signal, iso):
        """Noise variance ``fn(signal, iso)^2`` [DN^2], shape of ``signal``."""
        iso = iso.to(device=signal.device, dtype=signal.dtype).reshape(-1, 1, 1, 1)
        std = torch.as_tensor(self.fn(signal, iso), device=signal.device, dtype=signal.dtype)
        return (std**2).expand_as(signal)


def as_noise_profile(profile):
    """A ``NoiseProfile``, or a function ``std(signal, iso)`` wrapped in a ``FunctionProfile``."""
    if profile is None or isinstance(profile, NoiseProfile):
        return profile
    return FunctionProfile(profile)


def load_noise_profile(config, full_scale):
    """Create a noise profile from the ``"noise_profile"`` section of a sensor config.

    Keys:

    - ``"model"``: ``"poisson_gaussian"`` (keys ``"iso"``, ``"a"``, ``"b"``, and
      optionally ``"sampling"``) or ``"table"`` (keys ``"iso"``, ``"signal"``,
      ``"std"``).
    - ``"units"``: ``"dn"`` (default), signal above the black level in DN; or
      ``"normalized"``, signal as a fraction of full scale ``white - black``,
      as in the DNG ``NoiseProfile`` tag. Normalized values are converted to DN:
      ``a * full_scale``, ``b * full_scale^2``, and the table's signal and std
      times ``full_scale``.

    Args:
        config (dict or str): The section, or a path to a JSON file with it.
        full_scale (float): ``white_level - black_level`` [DN].

    Returns:
        NoiseProfile: The profile, in DN.

    Raises:
        ValueError: If the model or units are unknown, or a key is missing.
    """
    if isinstance(config, str):
        with open(config, "r") as f:
            config = json.load(f)
    model, units = config.get("model"), config.get("units", "dn")
    if model not in PROFILE_MODELS:
        raise ValueError(f"Unknown noise profile model: {model}; one of {PROFILE_MODELS}")
    if units not in PROFILE_UNITS:
        raise ValueError(f"Unknown noise profile units: {units}; one of {PROFILE_UNITS}")
    required = ("iso", "a", "b") if model == "poisson_gaussian" else ("iso", "signal", "std")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f'Noise profile "{model}" is missing {missing}.')
    scale = float(full_scale) if units == "normalized" else 1.0

    if model == "poisson_gaussian":
        return PoissonGaussianProfile(
            iso=config["iso"],
            a=[v * scale for v in config["a"]],
            b=[v * scale**2 for v in config["b"]],
            sampling=config.get("sampling", "poisson"),
        )
    return TabulatedProfile(
        iso=config["iso"],
        signal=[v * scale for v in config["signal"]],
        std=[[v * scale for v in row] for row in config["std"]],
    )
