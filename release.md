# v0.1.0 发布记录

本版实现历史导入、自动规则清洗、用户语言目标构造、完整本地模型发现、第一轮 LoRA SFT 入口及聊天。

## 已执行

- Python 编译与 CLI 基础运行检查。
- 人工构造的 Codex、OpenCode 导出、统一 JSON 输入回归检查。
- 数据过滤与仅最后回答训练的导出配置检查。
- 演示历史到训练数据的 CPU 流程检查。

## 尚待实际运行确认

- 当前打包版本在用户 GPU 上的完整训练与 adapter 重载。
- 不同版本 Codex 和 OpenCode 客户端的完整兼容性。
- 豆包桌面缓存读取。
- 风格效果、长对话稳定性、能力保留和性能指标。

此前 SFP 训练原型在 Qwen3-VL-4B-Instruct、H20、PyTorch 2.6.0+cu124、Transformers 4.57.1、LLaMA-Factory 0.9.4 上完成过 SFT、DPO 和 ORPO 实验。本次代码整理后未重新执行 GPU 训练，原型结果不自动代表本版效果。

## 依赖与配置

数据导入阶段仅需要 Python 标准库。训练环境的 CUDA/PyTorch 由用户选择，train extra 安装 LLaMA-Factory 及所需 Python 库。建议使用独立环境，记录解析后的实际依赖版本。bf16 预设需兼容硬件。
