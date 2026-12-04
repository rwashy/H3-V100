# H3 V100 Optimize 2.1.0-rc1

本包适用于 Windows x64、CPython 3.12、PyTorch 2.8.0+cu128 与 Tesla V100 SM70。需使用支持 MiniMax H3 与 DynamicVRAM 的 ComfyUI。图像 W4A8 已在 ComfyUI 0.46.4、comfy-kitchen 0.2.41、CuPy 13.6.0 上验证。可选的 W4 与视频 VAE 融合路径使用兼容的 CuPy。

1. 关闭 ComfyUI，将旧的两个节点目录移到 custom_nodes 以外备份。将运行包中的 H3_V100、H3_V100_VideoVAE_Dev 两个目录直接解压到 ComfyUI/custom_nodes 并重启。
2. 视频 MODEL 先经过 LoRA 加载器，再接 H3 V100 Optimize。将输出连到两段采样器。后端可选 Flash 或 SOL，EasyCache 单独设置。W4A8 图像采用单卡 Flash、EasyCache Off。视频请使用可用的 DynamicVRAM 配置并关闭 fast fp16_accumulation。
3. 将视频 VAE 加载器输出接到 H3 V100 Video VAE Optimize，再接原来的 VAE Decode。编码及音频分支仍接原来的 VAE。直连原解码器可恢复原生解码。
4. Final 为正常出片模式，Preview 使用较小重叠。Auto 按任务决定是否拆到两卡，Single 固定单卡，Dual 会尝试较小的多时间块任务。视频 VAE 的选卡在该节点内设置。

速度、音画差异和下游扩展兼容性见 [更新说明](RELEASE_NOTES.md)。许可和组件来源见 [NOTICE.md](NOTICE.md)。源码包见 [SOURCE.md](SOURCE.md)。
