"""Color filter array (CFA): the Bayer layout and mosaic sampling.

Supported Bayer patterns (the four common 2x2 layouts):
    - "rggb", "bggr", "grbg", "gbrg"
"""

import torch

# 2x2 Bayer tile offsets (row, col) for each color-filter position.
# ``gr`` is the green pixel that shares a row with red; ``gb`` is the green
# pixel that shares a row with blue. Red and blue always sit on opposite
# corners of the 2x2 tile, with the two greens on the other diagonal.
BAYER_OFFSETS = {
    "rggb": {"r": (0, 0), "gr": (0, 1), "gb": (1, 0), "b": (1, 1)},
    "bggr": {"r": (1, 1), "gr": (1, 0), "gb": (0, 1), "b": (0, 0)},
    "grbg": {"r": (0, 1), "gr": (0, 0), "gb": (1, 1), "b": (1, 0)},
    "gbrg": {"r": (1, 0), "gr": (1, 1), "gb": (0, 0), "b": (0, 1)},
}


def check_pattern(bayer_pattern):
    """Normalize and validate a Bayer pattern.

    Args:
        bayer_pattern (str): Bayer pattern, e.g. "rggb" (case-insensitive).

    Returns:
        str: The lowercase pattern.

    Raises:
        ValueError: If the pattern is not one of the supported patterns.
    """
    bayer_pattern = bayer_pattern.lower()
    if bayer_pattern not in BAYER_OFFSETS:
        raise ValueError(
            f"Unsupported bayer_pattern: {bayer_pattern!r}. "
            f"Supported patterns: {sorted(BAYER_OFFSETS)}."
        )
    return bayer_pattern


def color_masks(H, W, bayer_pattern, device=None):
    """Per-color sampling masks of a Bayer mosaic.

    Args:
        H (int): Image height.
        W (int): Image width.
        bayer_pattern (str): Bayer pattern, one of "rggb", "bggr", "grbg", "gbrg".
        device: Target device for the masks.

    Returns:
        torch.Tensor: Masks of shape (3, H, W) for R, G (both greens), and B,
            with ones at the positions sampled by that color.
    """
    offsets = BAYER_OFFSETS[bayer_pattern]
    masks = torch.zeros((3, H, W), device=device)
    for c, name in ((0, "r"), (1, "gr"), (1, "gb"), (2, "b")):
        r0, c0 = offsets[name]
        masks[c, r0::2, c0::2] = 1
    return masks


def mosaic(img, bayer_pattern):
    """Sample an RGB image through the color filter array.

    Samples one channel per pixel according to ``bayer_pattern``: R from the red
    channel, both greens from the green channel, B from the blue channel.

    Args:
        img (torch.Tensor): RGB image, shape [3, H, W] or [B, 3, H, W].
        bayer_pattern (str): Bayer pattern, one of "rggb", "bggr", "grbg", "gbrg".

    Returns:
        torch.Tensor: Bayer image, shape [1, H, W] or [B, 1, H, W].

    Raises:
        ValueError: If the input does not have 3 or 4 dimensions, or if the
            channel dimension is not 3.
    """
    if img.ndim == 3:
        # Input shape: [3, H, W]
        batch_dim = False
        C, H, W = img.shape
    elif img.ndim == 4:
        # Input shape: [B, 3, H, W]
        batch_dim = True
        B, C, H, W = img.shape
    else:
        raise ValueError(
            "Input image must have 3 or 4 dimensions corresponding to [3, H, W] or [B, 3, H, W]."
        )

    if C != 3:
        raise ValueError("Input image must have 3 channels corresponding to RGB.")

    offsets = BAYER_OFFSETS[bayer_pattern]
    # (channel index, (row offset, col offset)) for each sampled position.
    samples = [
        (0, offsets["r"]),
        (1, offsets["gr"]),
        (1, offsets["gb"]),
        (2, offsets["b"]),
    ]

    if batch_dim:
        bayer = torch.zeros((B, 1, H, W), dtype=img.dtype, device=img.device)
        for ch, (r0, c0) in samples:
            bayer[:, 0, r0::2, c0::2] = img[:, ch, r0::2, c0::2]
    else:
        bayer = torch.zeros((1, H, W), dtype=img.dtype, device=img.device)
        for ch, (r0, c0) in samples:
            bayer[0, r0::2, c0::2] = img[ch, r0::2, c0::2]

    return bayer
