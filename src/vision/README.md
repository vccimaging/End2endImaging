# Vision Package

Computer vision models used with the imaging pipeline, either as downstream tasks or to generate simulation inputs.

-   **`depth/`**: Depth estimation.
    -   `depth_anything.py`: `DepthAnythingV2Estimator` wraps Depth Anything V2 (Hugging Face Transformers) and maps its relative output to metric depth in mm, the format `Camera.render` expects for `render_mode="psf_patch_depth_interp"`.
