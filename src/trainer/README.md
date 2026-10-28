# Trainer Package

Datasets and loss functions for training networks in end-to-end imaging pipelines.

## `dataset.py`
PyTorch `Dataset` classes for loading images (`ImageDataset`, `PhotographicDataset`), plus helper functions to download several standard image datasets:
-   BSDS300
-   DIV2K
-   FLICK2K
-   DIV8K
-   MIT5K

## `loss/`
Loss functions for image reconstruction:
-   `perceptual_loss.py`: Perceptual loss based on VGG16 features.
-   `psnr_loss.py`: Peak Signal-to-Noise Ratio (PSNR) loss.
-   `ssim_loss.py`: Structural Similarity Index (SSIM) loss.
