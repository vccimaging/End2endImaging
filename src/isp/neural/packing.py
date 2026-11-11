"""Packing Bayer raw data into network input, and back.

A neural ISP takes the Bayer mosaic as 4 half-resolution channels in [0, 1].
The black and white levels come from the sensor's ``raw_format``.

Packing is by position in each 2x2 tile: channels are the (0, 0), (0, 1),
(1, 0), and (1, 1) pixels, which are R, Gr, Gb, B for an RGGB sensor. Other
Bayer patterns pack the same positions, and ``rggb2bayer`` restores the mosaic
for an ISP that demosaics with the sensor's pattern.
"""

import torch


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
