# Neural ISP

Neural network architectures that reconstruct images from raw or degraded captures. They serve as the learned ISP in end-to-end pipelines, trained jointly with the optics and sensor simulation.

Typical uses:
-   Reconstructing sharp images from optical aberrations and distortions.
-   Restoring image quality in end-to-end differentiable imaging pipelines.
-   Joint optics-network optimization for computational cameras.
-   Comparing network architectures for image restoration.

## Network Architectures

-   `unet.py`: UNet with residual blocks implementation by Xinge Yang, based on ResUNet-a architecture.
-   `nafnet.py`: NAFNet (Nonlinear Activation Free Network) implementation for image restoration.
-   `restormer.py`: Restormer - efficient Transformer for high-resolution image restoration.
-   `swinir.py`: SwinIR - image restoration using Swin Transformer architecture.
-   `dwdn.py`: DWDN - deep Wiener deconvolution with a NAFNet refinement network, using known PSFs.

## Raw Packing

-   `packing.py`: the network input format.
    -   `bayer2rggb` packs a Bayer raw image into 4 half-resolution channels in [0, 1], by position in each 2x2 tile, using the black and white levels from the sensor's `raw_format`. `rggb2bayer` is its inverse.
    -   `pack_input` builds the network input: RGGB, then the encoded ISO (`encode_iso`: `"linear"` or `"log2"`), then for `"rggbif"` the field channel (radial image height). `input_channels` gives the (input, target) channel counts of each format. `Camera.render` packs its outputs with these, supplying the ISO and the field from the sensor geometry.

## NeuralISP

-   `neural_isp.py`: `NeuralISP(network, raw_format, isp, input_format)` is a raw-to-RGB neural ISP. `forward` runs the network on packed input and returns RGGB; `to_rgb` unpacks RGGB with the raw format and finishes it with the classical ISP. The network is its only submodule: `parameters()` and `state_dict()` are the network's, and the classical ISP is held by reference, so training never updates its calibration. Scripts 7 and 8 save `model.network.state_dict()`, so checkpoints are the network alone.
