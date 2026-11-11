"""Packing Bayer raw data into network input, and back.

A neural ISP takes the Bayer mosaic as 4 half-resolution channels in [0, 1].
The black and white levels come from the sensor's ``raw_format``. The network
input formats (``INPUT_FORMATS``) add conditioning channels after them:

    - ``"rggbi"``: RGGB and ISO.
    - ``"rggbif"``: RGGB, ISO, and field (radial image height).

Packing is by position in each 2x2 tile: channels are the (0, 0), (0, 1),
(1, 0), and (1, 1) pixels, which are R, Gr, Gb, B for an RGGB sensor. Other
Bayer patterns pack the same positions, and ``rggb2bayer`` restores the mosaic
for an ISP that demosaics with the sensor's pattern.
"""

import torch

# Network (input, target) channels of each output type of Camera.render.
# "rgb" is the ISP's RGB image; the others are packed RGGB plus conditioning.
CHANNELS = {"rgb": (3, 3), "rggbi": (5, 4), "rggbif": (6, 4)}
INPUT_FORMATS = ("rggbi", "rggbif")
ISO_ENCODINGS = ("linear", "log2")


def input_channels(output_type):
    """Return ``(input_channels, target_channels)`` of a network for an output type.

    Args:
        output_type (str): One of ``"rgb"``, ``"rggbi"``, ``"rggbif"``.

    Returns:
        tuple[int, int]: ``(input_channels, target_channels)``.

    Raises:
        ValueError: If ``output_type`` is unknown.
    """
    if output_type not in CHANNELS:
        raise ValueError(f"Unknown output_type: {output_type}")
    return CHANNELS[output_type]


def encode_iso(iso, encoding="linear", iso_scale=1000):
    """Encode ISO as a network conditioning value.

    Args:
        iso (torch.Tensor): ISO, shape (B,).
        encoding (str, optional): ``"linear"`` (``iso / iso_scale``) or ``"log2"``
            (``log2(iso / 100) / 8``: 0 at ISO 100, 1 at ISO 25600). Defaults to
            ``"linear"``.
        iso_scale (float, optional): Scale of the linear encoding. Defaults to 1000.

    Returns:
        torch.Tensor: Encoded ISO, shape (B,).

    Raises:
        ValueError: If ``encoding`` is unknown.
    """
    if encoding == "log2":
        return torch.log2(iso / 100) / 8
    if encoding == "linear":
        return iso / iso_scale
    raise ValueError(f"Unknown iso_encoding: {encoding}")


def pack_input(bayer, raw_format, iso, field=None, input_format="rggbif", iso_encoding="linear", iso_scale=1000):
    """Pack a Bayer raw image into network input: RGGB, then conditioning channels.

    Args:
        bayer (torch.Tensor): Bayer raw image (B, 1, H, W), range
            [~black_level, white_level].
        raw_format: The sensor's ``raw_format``: black and white levels.
        iso (torch.Tensor): ISO of each image, shape (B,).
        field (torch.Tensor, optional): Radial image height of each packed pixel,
            shape (B, H/2, W/2). Required for ``"rggbif"``.
        input_format (str, optional): ``"rggbi"`` or ``"rggbif"``. Defaults to
            ``"rggbif"``.
        iso_encoding (str, optional): See ``encode_iso``. Defaults to ``"linear"``.
        iso_scale (float, optional): See ``encode_iso``. Defaults to 1000.

    Returns:
        torch.Tensor: Network input, shape (B, 5 or 6, H/2, W/2).

    Raises:
        ValueError: If ``input_format`` is unknown, or ``"rggbif"`` has no field.
    """
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"Unknown input format: {input_format}; one of {INPUT_FORMATS}")
    rggb = bayer2rggb(bayer, raw_format.black_level, raw_format.white_level)  # (B, 4, H/2, W/2)
    B, _, H, W = rggb.shape
    iso_channel = encode_iso(iso, iso_encoding, iso_scale).view(-1, 1, 1, 1).repeat(1, 1, H, W)
    if input_format == "rggbi":
        return torch.cat([rggb, iso_channel], dim=1)
    if field is None:
        raise ValueError('input_format "rggbif" needs the field channel.')
    return torch.cat([rggb, iso_channel, field.unsqueeze(1)], dim=1)


def bayer2rggb(bayer_nbit, black_level, white_level):
    """Pack a Bayer raw image into 4 channels, normalized to [0, 1].

    Args:
        bayer_nbit: Tensor of shape (B, 1, H, W) or (H, W), range
            [~black_level, white_level].
        black_level (float): Raw value of zero signal [DN].
        white_level (float): Raw value at full scale [DN].

    Returns:
        rggb: Tensor of shape (B, 4, H/2, W/2) or (4, H/2, W/2), range [0, 1].
    """
    if len(bayer_nbit.shape) == 2:
        bayer_nbit = bayer_nbit.unsqueeze(0).unsqueeze(0)
        single_image = True
    else:
        single_image = False

    B, _, H, W = bayer_nbit.shape
    bayer_rggb = torch.zeros(
        (B, 4, H // 2, W // 2), dtype=bayer_nbit.dtype, device=bayer_nbit.device
    )

    bayer_rggb[:, 0, :, :] = bayer_nbit[:, 0, 0:H:2, 0:W:2]
    bayer_rggb[:, 1, :, :] = bayer_nbit[:, 0, 0:H:2, 1:W:2]
    bayer_rggb[:, 2, :, :] = bayer_nbit[:, 0, 1:H:2, 0:W:2]
    bayer_rggb[:, 3, :, :] = bayer_nbit[:, 0, 1:H:2, 1:W:2]

    # Data range [black_level, white_level] -> [0, 1]
    rggb = (bayer_rggb - black_level) / (white_level - black_level)

    if single_image:
        rggb = rggb.squeeze(0)

    return rggb


def rggb2bayer(rggb, black_level, white_level):
    """Unpack 4-channel raw data into a Bayer raw image, the inverse of ``bayer2rggb``.

    Args:
        rggb: Tensor of shape (4, H/2, W/2) or (B, 4, H/2, W/2), range [0, 1].
        black_level (float): Raw value of zero signal [DN].
        white_level (float): Raw value at full scale [DN].

    Returns:
        bayer: Tensor of shape (1, H, W) or (B, 1, H, W), range
            [~black_level, white_level].
    """
    if len(rggb.shape) == 3:
        rggb = rggb.unsqueeze(0)
        single_image = True
    else:
        single_image = False

    B, _, H, W = rggb.shape
    bayer = torch.zeros((B, 1, H * 2, W * 2), dtype=rggb.dtype).to(rggb.device)

    bayer[:, 0, 0 : 2 * H : 2, 0 : 2 * W : 2] = rggb[:, 0, :, :]
    bayer[:, 0, 0 : 2 * H : 2, 1 : 2 * W : 2] = rggb[:, 1, :, :]
    bayer[:, 0, 1 : 2 * H : 2, 0 : 2 * W : 2] = rggb[:, 2, :, :]
    bayer[:, 0, 1 : 2 * H : 2, 1 : 2 * W : 2] = rggb[:, 3, :, :]

    # Data range [0, 1] -> [black_level, white_level]
    bayer = bayer * (white_level - black_level) + black_level

    if single_image:
        bayer = bayer.squeeze(0)

    return bayer
