# H3 V100 Optimize 2.1.0-rc1

[简体中文](README_zh-CN.md) · [Release results](RELEASE_NOTES.md) · [Notices](NOTICE.md)

Windows x64, CPython 3.12, PyTorch 2.8.0+cu128, V100 SM70. Use an H3-capable ComfyUI installation with DynamicVRAM enabled. Optional W4 and video VAE kernels use a compatible CuPy installation. W4 image inference was validated with ComfyUI 0.46.4, comfy-kitchen 0.2.41 and CuPy 13.6.0.

Stop ComfyUI, move previous copies outside custom_nodes and extract both node directories directly into ComfyUI/custom_nodes. Restart. Connect the model after the LoRA loader to H3 V100 Optimize and use its output for both samplers. W4A8 image inference uses single-GPU Flash and EasyCache Off. Avoid fast fp16_accumulation for H3 video.

For optimized video decoding, connect the video VAE loader to H3 V100 Video VAE Optimize and its output to the existing VAE Decode node. Use the original VAE for encoding and the original audio branch. Final + Auto chooses the decode schedule. Single and Dual override the preference. For native decoding connect the original VAE directly to VAE Decode.

Both Flash operators and their Windows binary match v2.0.3. The optional SOL route planner is distributed separately within the node directory. See [corresponding source](SOURCE.md).
