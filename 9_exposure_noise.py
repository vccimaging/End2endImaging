"""Exposure and noise: how scene brightness changes the simulated image.

Runs three brightness sweeps through Camera.render and saves a figure:
    1. Lux level with auto exposure: AE keeps the image brightness, but raises
       ISO in dim light, so noise grows.
    2. Lux level with a fixed exposure (1/60 s, ISO 400): brightness follows the
       lux level; bright scenes clip, dim scenes are dark and noisy.
    3. Legacy mode (no lux) at ISO 400: the input sRGB image itself is scaled,
       since linear [0, 1] maps directly to the raw range.
Each panel reports the exposure used and the raw SNR on the green channels.

Usage:
    python 9_exposure_noise.py [--out results/exposure_noise.png]
"""

import argparse
import contextlib
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src import Camera

# The noise comes from canon_r6.json, which has assumed typical full-frame values,
# not R6 measurements. Without a full well the sensor counts no electrons, so it has no noise;
# a calibrated noise profile, if the config has one, is switched off too.
NOISE_OFF = {"full_well": None, "read_noise_pre_gain": 0.0, "read_noise_post_gain": 0.0, "noise_profile": None}


@contextlib.contextmanager
def noise_off(sensor):
    """Switch the sensor noise off, and restore it on exit."""
    saved = {key: getattr(sensor, key) for key in NOISE_OFF}
    for key, value in NOISE_OFF.items():
        setattr(sensor, key, value)
    try:
        yield
    finally:
        for key, value in saved.items():
            setattr(sensor, key, value)


def load_image(path="./datasets/bird.png", res=256):
    """Center-crop and resize an sRGB image to (1, 3, res, res) in [0, 1]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    img = np.array(img.resize((res, res), Image.BICUBIC))
    return torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0


def render(camera, img, settings):
    """Render one capture.

    Returns:
        tuple: (RGGB in [0, 1], (1, 4, H/2, W/2); data_dict with the settings 3A picked).
    """
    torch.manual_seed(0)
    data_dict = {"img": img.clone(), "field_center": torch.zeros(1, 2)}
    data_dict.update({k: torch.tensor([float(v)]) for k, v in settings.items()})
    with torch.no_grad():
        data_lq, _ = camera.render(data_dict, render_mode="psf_patch", output_type="rggbif")
    return data_lq[:, :4], data_dict  # channels 4, 5 are ISO and field


def capture(camera, img, **settings):
    """Simulate one capture with and without noise.

    Args:
        camera: Camera.
        img: sRGB image, (1, 3, H, W).
        **settings: "lux", "exposure_time", "iso" overrides for data_dict.

    Returns:
        tuple: (noisy RGB image (H, W, 3), raw SNR [dB], exposure time [s] or None,
            ISO, clipped pixel fraction).
    """
    rggb = {}
    for noisy in (True, False):
        with contextlib.nullcontext() if noisy else noise_off(camera.sensor):
            rggb[noisy], data_dict = render(camera, img, settings)

    # 3A writes the settings it picked back into data_dict
    exposure_time = data_dict.get("exposure_time")
    exposure_time = float(exposure_time[0]) if exposure_time is not None else None
    iso = float(data_dict["iso"][0])

    # Raw SNR on the green channels: clean signal mean over the noise std
    green = rggb[False][:, 1:3]
    noise_std = (rggb[True][:, 1:3] - green).std().item()
    snr_db = 20 * math.log10(max(green.mean().item(), 1e-9) / max(noise_std, 1e-12))
    clipped = (rggb[False] >= 0.999).float().mean().item()

    rgb = camera.raw2rgb(rggb[True]).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return rgb, snr_db, exposure_time, iso, clipped


def shutter(t):
    """Format an exposure time, e.g. 1/60 s."""
    if t is None:
        return "-"
    return f"1/{round(1 / t)} s" if t < 1 else f"{t:.1f} s"


def main(out_path="./results/exposure_noise.png"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    camera = Camera(
        lens_file="./datasets/lenses/camera/rf50mm_f1.8.json",
        sensor_file="./datasets/sensors/canon_r6.json",
        device=device,
    )
    img = load_image()

    # Sweeps: (row title, [(settings, image scale), ...])
    lux_levels = [1000, 100, 10, 1, 0.1]
    sweeps = [
        ("Auto exposure", [(dict(lux=lux), 1.0) for lux in lux_levels]),
        ("Fixed 1/60 s, ISO 400", [(dict(lux=lux, exposure_time=1 / 60, iso=400), 1.0) for lux in lux_levels]),
        ("Legacy mode, ISO 400", [(dict(iso=400), scale) for scale in [1.0, 0.5, 0.25, 0.1, 0.05]]),
    ]

    rows = []
    print(f"{'Sweep':<24}{'Input':<12}{'Exposure':<10}{'ISO':>7}{'SNR [dB]':>10}{'Clipped':>9}")
    for title, sweep in sweeps:
        row = []
        for settings, scale in sweep:
            rgb, snr_db, t, iso, clipped = capture(camera, img * scale, **settings)
            source = f"{settings['lux']:g} lux" if "lux" in settings else f"input x{scale:g}"
            label = f"{source}\n{shutter(t)}, ISO {iso:.0f}\nSNR {snr_db:.1f} dB"
            if clipped > 0.01:
                label += f", {clipped:.0%} clipped"
            row.append((rgb, label))
            print(f"{title:<24}{source:<12}{shutter(t):<10}{iso:>7.0f}{snr_db:>10.1f}{clipped:>9.1%}")
        rows.append((title, row))

    # Last row: 4x crops of the auto exposure sweep show the noise grain
    h, w = rows[0][1][0][0].shape[:2]
    crop = (slice(3 * h // 8, 5 * h // 8), slice(3 * w // 8, 5 * w // 8))
    rows.append(("Auto exposure, 4x crop", [(rgb[crop], label.split("\n")[0]) for rgb, label in rows[0][1]]))

    fig, axes = plt.subplots(len(rows), 5, figsize=(13, 3.15 * len(rows)), dpi=110)
    for r, (title, row) in enumerate(rows):
        for c, (rgb, label) in enumerate(row):
            ax = axes[r, c]
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(label, fontsize=9)
        axes[r, 0].set_ylabel(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="./results/exposure_noise.png", help="Output figure path.")
    main(parser.parse_args().out)
