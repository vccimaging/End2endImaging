"""Neural ISP: a restoration network on packed raw data, finished by a classical ISP."""

import torch.nn as nn

from .packing import INPUT_FORMATS, input_channels, rggb2bayer


class NeuralISP(nn.Module):
    """Raw-to-RGB neural ISP.

    The network maps packed raw input (``pack_input``: RGGB plus ISO and field
    channels) to clean RGGB in [0, 1]. ``to_rgb`` unpacks that to a Bayer image
    with the sensor's raw format and runs a classical ISP for the RGB image.

    The network is the only submodule, so ``parameters()`` and ``state_dict()``
    are the network's own (with a ``network.`` prefix). The classical ISP is held
    by reference: training may augment it, it is not trained, and checkpoints do
    not overwrite its calibration.

    Attributes:
        network (nn.Module): Restoration network, packed input to RGGB.
        raw_format: Black level, white level, and Bayer pattern of the raw data.
        isp (nn.Module): Classical ISP for ``to_rgb``, Bayer [DN] to RGB.
        input_format (str): Network input format, ``"rggbi"`` or ``"rggbif"``.
    """

    def __init__(self, network, raw_format, isp, input_format="rggbif"):
        """Initialize the neural ISP.

        Args:
            network (nn.Module): Restoration network. If it has ``in_chan`` and
                ``out_chan`` attributes, they are checked against ``input_format``.
            raw_format: The sensor's ``raw_format``.
            isp (nn.Module): Classical ISP, Bayer [DN] to RGB, e.g. ``camera.isp``.
            input_format (str, optional): ``"rggbi"`` or ``"rggbif"``. Defaults to
                ``"rggbif"``.

        Raises:
            ValueError: If the raw data has no Bayer pattern, ``input_format`` is
                unknown, or the network's channel counts do not match it.
        """
        super().__init__()
        if raw_format.bayer_pattern is None:
            raise ValueError("NeuralISP packs Bayer raw data; the raw format has no Bayer pattern.")
        if input_format not in INPUT_FORMATS:
            raise ValueError(f"Unknown input format: {input_format}; one of {INPUT_FORMATS}")
        expected = input_channels(input_format)
        found = (getattr(network, "in_chan", None), getattr(network, "out_chan", None))
        if None not in found and found != expected:
            raise ValueError(
                f"Network channels (in, out) = {found} do not match input format "
                f'"{input_format}", which needs {expected}.'
            )
        self.network = network
        self.raw_format = raw_format
        self.input_format = input_format
        object.__setattr__(self, "isp", isp)  # a reference, not a submodule

    def forward(self, inputs):
        """Restore packed raw input.

        Args:
            inputs (torch.Tensor): Packed input, shape (B, C, H/2, W/2).

        Returns:
            torch.Tensor: RGGB, shape (B, 4, H/2, W/2), nominally [0, 1] (not clamped).
        """
        return self.network(inputs)

    def unpack(self, rggb):
        """Unpack RGGB in [0, 1] to a Bayer image [DN] in the sensor's raw format.

        Args:
            rggb (torch.Tensor): Shape (B, 4, H/2, W/2).

        Returns:
            torch.Tensor: Bayer image, shape (B, 1, H, W).
        """
        return rggb2bayer(rggb, self.raw_format.black_level, self.raw_format.white_level)

    def to_rgb(self, rggb):
        """Finish RGGB in [0, 1] (network output or target) to an RGB image with the classical ISP.

        Args:
            rggb (torch.Tensor): Shape (B, 4, H/2, W/2).

        Returns:
            torch.Tensor: RGB image, shape (B, 3, H, W), range [0, 1].
        """
        return self.isp(self.unpack(rggb))
