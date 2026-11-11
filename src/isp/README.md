# ISP Package

Image signal processing: converts raw sensor captures into display images.

ISP stages only process pixels. Capture settings are chosen by the 3A controllers in `src/camera.py`; the ISP provides the gray-world statistic (`gray_world_gains`) that auto white balance uses. The Bayer layout comes from the sensor's color filter array (`src/sensor/cfa.py`).

-   **`classical/`**: Hand-designed ISP stages (black level, demosaic, white balance, color matrix, gamma, ...) and the pipelines built from them (`SimpleISP`, `InvertibleISP`, `MonoISP`, `GammaISP`, `OpenISP`). See [classical/README.md](classical/README.md).
-   **`neural/`**: Neural ISPs, networks that reconstruct images from raw captures (`NAFNet`, `UNet`, `Restormer`, `SwinIR`, `DWDN`), and packing Bayer raw data into network input (`bayer2rggb`, `rggb2bayer`). See [neural/README.md](neural/README.md).
