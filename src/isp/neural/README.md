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

-   `packing.py`: `bayer2rggb` packs a Bayer raw image into 4 half-resolution channels in [0, 1], by position in each 2x2 tile, using the black and white levels from the sensor's `raw_format`. `rggb2bayer` is its inverse, used to run the classical ISP on network outputs.
