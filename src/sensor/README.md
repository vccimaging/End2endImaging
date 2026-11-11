# Sensor

Image sensors: sensor-plane illuminance [lux] to raw digital numbers [DN]. The pixel model lives in the base `Sensor` (`sensor.py`); `RGBSensor` adds a Bayer color filter array and `MonoSensor` a monochrome response.

## Pixel model

Per pixel, in order:

1. **Photoelectrons.** An exposure `H = E * t` [lux·s] gives on average `H * electrons_per_lux_s` electrons, with Poisson shot noise, clipped at the full well.
2. **Read noise before the gain** [e⁻ rms]: pixel source follower and readout, input referred.
3. **Analog gain** `g_a`. At unity gain the system gain is `K = (white_level - black_level) / full_well` [DN/e⁻]: the full well fills the ADC at base ISO. Conversion gain [µV/e⁻] and ADC range only enter through this ratio.
4. **Read noise after the gain** [DN rms]: ADC and downstream electronics. Analog gain does not amplify it.
5. **ADC**: offset by the black level, quantized, clipped to `[0, white_level]`.
6. **Digital gain** `g_d` on the digital numbers, quantized again, so output levels are `g_d` DN apart.

ISO sets the total gain `g_a * g_d = ISO / iso_base`. Analog gain covers it up to `analog_gain_max`, digital gain the rest.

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

A missing key turns its term off: without `full_well` there is no shot noise, and missing read noise is zero. The constructor defaults of `RGBSensor` and `MonoSensor` (6000 e⁻ full well, 3 e⁻ read noise) apply only when building a sensor in code.

Configs with the older keys `shot_noise_std_alpha` and `read_noise_std` (both in DN at base ISO) are converted on load: `K = alpha²`, `full_well = (white_level - black_level) / K`, and `read_noise_pre_gain = read_noise_std / K`. `shot_noise_std_beta` has no physical equivalent, so a nonzero value is an error.

`canon_r6.json` has assumed typical full-frame values, not R6 measurements: 50,000 e⁻ full well, 1.5 e⁻ before and 3 DN after the analog gain, and analog gain up to 64 (ISO 6400). With 14 bits and a 2048 DN black level, `K = 0.287` DN/e⁻, so the read noise is about 10.6 e⁻ at ISO 100 and 1.5 e⁻ from ISO 6400 up. Replace them with fitted values when you have measurements.

To fit the two read noise terms from measured read noise per ISO in DN, such as [photonstophotos](https://www.photonstophotos.net/Charts/RN_ADU.htm), fit `σ_DN(G)² = (K G σ_pre)² + σ_post²` over the ISOs with analog gain.

## Modelling choices

- **Saturation.** At base ISO the full well and the ADC full scale coincide, so saturated pixels still carry read noise a few DN below the white level. From twice base ISO up, the ADC clips first and saturated pixels read exactly the white level.
- **ISO below base** is digital gain below 1: the raw white point drops below `white_level`. Real "L" ISOs record at base gain and pull the image later. Auto exposure never goes below `iso_range[0]`.
- **Gradients.** Quantization and shot noise use straight-through gradients, so `capture` is differentiable in the illuminance.
- **Not modelled**: dark current, pixel response and offset nonuniformity (PRNU, DSNU), row noise, and dual conversion gain.
