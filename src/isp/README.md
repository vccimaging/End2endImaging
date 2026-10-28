# ISP Package

Image signal processing: converts raw sensor captures into display images.

-   **`classical/`**: Hand-designed ISP stages (black level, demosaic, white balance, color matrix, gamma, ...) and the pipelines built from them (`SimpleISP`, `InvertibleISP`, `OpenISP`). See [classical/README.md](classical/README.md).
-   **`neural/`**: Neural ISPs, networks that reconstruct images from raw captures (`NAFNet`, `UNet`, `Restormer`, `SwinIR`, `DWDN`). See [neural/README.md](neural/README.md).
