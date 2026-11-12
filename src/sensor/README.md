# Sensor

Image sensors: sensor-plane illuminance [lux] to raw digital numbers [DN]. The pixel model lives in the base `Sensor` (`sensor.py`); `RGBSensor` adds a Bayer color filter array and `MonoSensor` a monochrome response. When only measured raw noise statistics are known, a calibrated noise profile (`noise_profile.py`) replaces the pixel noise model, see [Calibrated noise profiles](#calibrated-noise-profiles).

## Pixel model

Per pixel, in order:

1. **Photoelectrons.** An exposure `H = E * t` [lux·s] gives on average `H * electrons_per_lux_s` electrons, with Poisson shot noise, clipped at the full well.
2. **Read noise before the gain** [e⁻ rms]: pixel source follower and readout, input referred.
3. **Analog gain** `g_a`. At unity gain the system gain is `K = (white_level - black_level) / full_well` [DN/e⁻]: the full well fills the ADC at base ISO. Conversion gain [µV/e⁻] and ADC range only enter through this ratio.
4. **Read noise after the gain** [DN rms]: ADC and downstream electronics. Analog gain does not amplify it.
5. **ADC**: offset by the black level, quantized, clipped to `[0, white_level]`.
6. **Digital gain** `g_d` on the digital numbers, quantized again, so output levels are `g_d` DN apart.

ISO sets the total gain `g_a * g_d = ISO / iso_base`. Analog gain covers it up to `analog_gain_max`, digital gain the rest. ISO itself is only the total: `Sensor.gains` splits it, and each stage uses its own part. Analog gain acts before the ADC, on the electrons and the read noise before the gain; digital gain acts after it, on everything the ADC outputs, including the read noise after the gain and the rounding. The exposure (`exposure_gain`) and the network's ISO channel use the total.

Raw noise variance above the black level [DN²], for a signal `S` [DN]:

```
var = K g_a g_d S  +  (K g_a g_d σ_pre)²  +  (g_d σ_post)²  +  g_d² / 12
       shot noise      read noise, pre-gain    read noise, post-gain   quantization
```

Referred to electrons, read noise falls as analog gain rises (the post-gain term shrinks), then stays flat once digital gain takes over.

## Sensitivity and ISO

The saturation-based ISO (ISO 12232) fixes the normalized signal per lux: `exposure_gain = t * ISO * exposure_calib / 78`, so auto exposure needs no electron count. The electron count follows from one of two parameters, and the other is derived:

- `iso_base`: `electrons_per_lux_s = iso_base * exposure_calib * full_well / 78`. The pixel size does not enter.
- `quantum_efficiency`: `electrons_per_lux_s = QE * pixel_area * 4.09e3`, the photons per lux·s per µm² of 555 nm light. The base ISO is derived, and the noise depends on the pixel size. `QE` is an effective value that folds in the color filter, fill factor, and scene spectrum, so a datasheet peak QE is only an order of magnitude.

Giving both is an error, as the base ISO would then disagree with the electron count.

## Config keys

| Key | Unit | Meaning |
|---|---|---|
| `bit`, `black_level` | bits, DN | ADC depth and black level pedestal |
| `iso_base` | ISO | ISO at unity gain (or give `quantum_efficiency`) |
| `quantum_efficiency` | | Effective quantum efficiency, see above |
| `full_well` | e⁻ | Full well capacity. `null`: no electron counting, so no shot noise and no pre-gain read noise |
| `read_noise_pre_gain` | e⁻ rms | Read noise before the analog gain |
| `read_noise_post_gain` | DN rms | Read noise after the analog gain |
| `analog_gain_max` | | Maximum analog gain; `null` is unlimited |
| `exposure_calib` | | The camera's ISO rating relative to saturation-based ISO (SOS/REI) |
| `noise_profile` | | Calibrated noise statistics in place of the pixel noise keys, see [below](#calibrated-noise-profiles) |

A missing key turns its term off: without `full_well` there is no shot noise, and missing read noise is zero. The constructor defaults of `RGBSensor` and `MonoSensor` (6000 e⁻ full well, 3 e⁻ read noise) apply only when building a sensor in code.

Configs with the older keys `shot_noise_std_alpha` and `read_noise_std` (both in DN at base ISO) are converted on load: `K = alpha²`, `full_well = (white_level - black_level) / K`, and `read_noise_pre_gain = read_noise_std / K`. `shot_noise_std_beta` has no pixel model equivalent, so a nonzero value is an error; give that noise as a calibrated profile instead.

A `"noise_profile"` section replaces these keys with measured noise statistics, see below.

`canon_r6.json` has assumed typical full-frame values, not R6 measurements: 50,000 e⁻ full well, 1.5 e⁻ before and 3 DN after the analog gain, and analog gain up to 64 (ISO 6400). With 14 bits and a 2048 DN black level, `K = 0.287` DN/e⁻, so the read noise is about 10.6 e⁻ at ISO 100 and 1.5 e⁻ from ISO 6400 up. Replace them with fitted values when you have measurements.

To fit the two read noise terms from measured read noise per ISO in DN, such as [photonstophotos](https://www.photonstophotos.net/Charts/RN_ADU.htm), fit `σ_DN(G)² = (K G σ_pre)² + σ_post²` over the ISOs with analog gain.

## Calibrated noise profiles

Without pixel-level data, the noise can come from statistics measured on raw files: flat and dark frames, a photon transfer curve, or the noise profile a camera writes into its DNGs. A noise profile gives the variance of the raw data [DN²] as a function of the clean signal `S` [DN above the black level] and the analog ISO. With one, the profile's measured noise replaces the shot and read noise stages of the pixel model; the gain chain stays the same (see below).

| Form | Class | Config `"model"` | Noise |
|---|---|---|---|
| Poisson-Gaussian, `var = a S + b` per ISO | `PoissonGaussianProfile` | `"poisson_gaussian"` | `a · Poisson(S / a)` plus Gaussian of variance `b`, or Gaussian of variance `max(a S + b, 0)` with `"sampling": "gaussian"` |
| Measured std at signal levels per ISO | `TabulatedProfile` | `"table"` | Gaussian; variance interpolated linearly in `S`, held outside the levels |
| Any function `std(S, iso)` [DN] | `FunctionProfile`, or pass the function | code only | Gaussian |

Shot noise std grows as `√S`, so it is the variance that is linear in the signal. A fit with the std itself linear in the signal, `std = a S + b` (as when pixel response nonuniformity dominates), or any other fitted function, goes in a config as a table sampled at enough levels, or in code as a function.

`a` [DN] is the shot noise slope (the system gain in DN per electron) and `b` [DN²] the variance at zero signal (the read noise variance, plus any offset of the fit). Some fits give `b < 0`; that needs `"sampling": "gaussian"`. Poisson sampling stays exact at low photon counts, where a Gaussian is not.

### ISO, analog gain, and digital gain

A profile describes the readout through the analog gain and the ADC. The sensor keeps the two gains apart, as in the pixel model:

1. **Analog gain** `g_a`: the clean signal at the ADC is `S = min(signal / g_d, g_a) · (white_level - black_level)`.
2. **Noise** from the profile at the analog ISO, `iso_base · g_a`.
3. **ADC**: black level, rounding, clipping.
4. **Digital gain** `g_d` on the digital numbers, rounded again, so output levels are `g_d` DN apart.

So the calibrated ISOs are analog ISOs: from base ISO (unity gain) up to `iso_base · analog_gain_max`, where the camera switches to digital gain. `analog_gain_max` (a top-level key, as for the pixel model) says where that is, and the sensor checks the profile against it:

- The lowest calibrated ISO is the base ISO; `iso_base` defaults to it. ISOs below base are digital gain below 1 on it.
- With `analog_gain_max`, the highest calibrated ISO must be `iso_base · analog_gain_max`. A calibrated ISO above it already includes digital gain, which the sensor applies itself, so it is an error; ISOs above it are digital gain on the top calibrated ISO, exactly as on a camera.
- Without `analog_gain_max`, all gain above base is analog, so each ISO up to the highest calibrated one uses its own measurement, digital gain or not.
- An analog ISO above the highest calibrated one is an error at capture. Analog gain amplifies the read noise before the gain but not after it, and a profile does not separate the two, so it cannot extrapolate. Calibrate that ISO, or set `analog_gain_max` if the camera reaches it with digital gain.

Between calibrated ISOs the variance is interpolated linearly in ISO, which is exact for `a`, as it is proportional to the gain. A function profile receives the analog ISO too.

### Config

A `"noise_profile"` section goes in place of the pixel noise keys (giving both is an error); `iso_base` and `analog_gain_max` stay top-level. The values here are illustrative, not a measured camera. The first example is analog up to ISO 6400; above it the sensor applies digital gain. The table is the same profile at ISO 100 and 1600 for 14 bits and a 2048 DN black level (full scale 14335 DN), with analog gain up to 16.

```json
"analog_gain_max": 64,
"noise_profile": {
    "model": "poisson_gaussian",
    "units": "dn",
    "iso": [100, 400, 1600, 6400],
    "a": [0.29, 1.15, 4.6, 18.4],
    "b": [100.0, 110.0, 160.0, 900.0]
}
```

```json
"analog_gain_max": 16,
"noise_profile": {
    "model": "table",
    "iso": [100, 1600],
    "signal": [0, 1000, 4000, 14335],
    "std": [[10.0, 19.7, 35.5, 65.2], [12.6, 69.0, 136.2, 257.1]]
}
```

`"units": "normalized"` takes the signal as a fraction of full scale `white_level - black_level`, as the DNG `NoiseProfile` tag does: its (S, O) pairs are `a` and `b` in these units, and they are converted on load (`a · full_scale`, `b · full_scale²`). DNG allows one pair per color plane; a profile has one pair per ISO, so take the green plane's or their mean. A DNG from a digitally gained ISO already includes that gain: use only the analog ISOs, and set `analog_gain_max`.

### In code

```python
from src.sensor import PoissonGaussianProfile, RGBSensor

profile = PoissonGaussianProfile(iso=[100, 1600], a=[0.29, 4.6], b=[100.0, 160.0])
sensor = RGBSensor(bit=14, black_level=2048, noise_profile=profile, analog_gain_max=16)
sensor = RGBSensor(bit=14, black_level=2048, noise_profile=lambda s, iso: 0.01 * s + 3.0)
```

`RGBSensor` and `MonoSensor` drop their default full well and read noise when given a profile; an explicit pixel noise parameter with a profile is an error. The ADC rounding adds `1/12` DN² to the profile's variance (times `g_d²` after digital gain); measured profiles already contain it, which matters only at low bit depth.

To use the pixel model instead, fit its parameters to a Poisson-Gaussian calibration over the analog ISOs, with analog gain `G = ISO / iso_base`: `a = K G`, so `K` is the slope of `a` against `G` and `full_well = (white_level - black_level) / K`; and `b = (K G σ_pre)² + σ_post²`. Because it separates the read noise before and after the analog gain, the pixel model can also go to analog ISOs that were not calibrated, which a profile cannot.

The older config keys `shot_noise_std_alpha` and `read_noise_std` still convert to the pixel model, as above. A nonzero `shot_noise_std_beta` (std `alpha √S + beta`) has no pixel model equivalent: give that noise as a `"table"` profile.

## Modelling choices

- **Saturation.** At base ISO the full well and the ADC full scale coincide, so saturated pixels still carry read noise a few DN below the white level. From twice base ISO up, the ADC clips first and saturated pixels read exactly the white level.
- **ISO below base** is digital gain below 1: the raw white point drops below `white_level`. Real "L" ISOs record at base gain and pull the image later. Auto exposure never goes below `iso_range[0]`.
- **Gradients.** Quantization and shot noise use straight-through gradients, so `capture` is differentiable in the illuminance.
- **Not modelled**: dark current, pixel response and offset nonuniformity (PRNU, DSNU), row noise, and dual conversion gain.
