# SFP-RAT

基于本地对话的个性化语言风格 LoRA 微调。

自动读取历史、清洗筛选、构建用户语言与回答目标，在本地开源模型上执行第一轮 SFT，并提供原版与个人 adapter 对比聊天。

首版采用命令行，数据准备可以在普通电脑上完成。训练预设面向 Linux、NVIDIA CUDA 和 BF16。历史训练原型已在 H20 上运行；本次仓库整理版本通过 CPU 数据流程检查，GPU 训练和真实客户端版本兼容性仍需实际验证。

## Quick Start

Python 3.10+，建议 Python 3.11。先创建独立 Python 环境，再安装项目。

```bash
git clone <本仓库的 GitHub 地址>
cd SFP-RAT
python -m pip install -e .
sfp init
sfp discover
```

本地有 Codex 或 OpenCode 历史时，自动准备数据。

```bash
sfp prepare
```

已有 Linux CUDA/PyTorch 环境的用户安装训练依赖，然后选择已有的完整模型目录。

```bash
python -m pip install -e '.[train]'
sfp train --model /path/to/Qwen3-VL-4B-Instruct --gpu 0
sfp chat --gpu 0 --compare
```

同样可以将数据准备与训练合为一条命令。

```bash
sfp run --model /path/to/Qwen3-VL-4B-Instruct --gpu 0
```

`--workspace` 是全局参数，放在子命令前。默认工作目录为当前目录下的 `workspace/`。

```bash
sfp --workspace /path/to/my-private-workspace prepare --source codex
sfp --workspace /path/to/my-private-workspace train --model /path/to/model --gpu 2
sfp --workspace /path/to/my-private-workspace chat --compare --gpu 2
```

## 历史来源

| 应用 | 首版入口 | 状态 |
| --- | --- | --- |
| Codex | `CODEX_HOME`，未设置时使用 `~/.codex`，读取 `sessions/` 和 `archived_sessions/` 下的 `rollout-*.jsonl` | 实现默认目录发现和 JSONL 解析 |
| OpenCode | 检测本地 CLI，自动调用会话列表和导出命令；支持指定已导出的 JSON | 实现当前与旧版导出命令回退，实际兼容性取决于客户端版本 |
| 豆包 | `--source doubao --path /path/to/export.json` | 试验性 JSON 导入；官方本地历史文件路径尚未确认 |

Codex 官方配置文档将 `CODEX_HOME` 默认值定义为 `~/.codex`。Windows 对应当前用户目录下的 `.codex`。OpenCode 官方提供会话 JSON 导出接口，代码优先使用该接口读取会话。OpenCode CLI 未提供或未列出的会话不会被声明为已完整导入。

豆包官网未找到可确认的默认完整历史存储路径，首版显式报告这个状态。豆包 JSON 导入接受下方统一格式和 ShareGPT `conversations` 格式，需要已有可读取的导出文件。豆包客户端专有缓存、数据库与第三方插件输出的其他结构待后续适配。

```bash
sfp prepare --source codex --path /path/to/.codex
sfp prepare --source opencode --path /path/to/session-export.json
sfp prepare --source doubao --path /path/to/doubao-export.json
```

以下为可接受的统一导出格式。

```json
{
  "id": "conversation-1",
  "messages": [
    {"role": "user", "content": "用两句话解释梯度累积。"},
    {"role": "assistant", "content": "把多个小批次的梯度累积起来，再统一更新参数。这样可以用较小的单次批量模拟更大的有效批量。"}
  ]
}
```

官方入口说明见 [docs/sources.md](docs/sources.md)。

## 自动清洗与学习目标

- 过滤工具事件、思考过程、动作审查记录、缺失回答、部分中断事件和包含坏字符的问答。
- 对常见令牌、邮件和用户路径做规则脱敏。自动脱敏仍可能漏掉具体业务或个人信息。
- 根据显式负面追问、重复长行、极长无标点片段、代码占比等启发式过滤样本，并保存原因统计。
- 对保留的回答目标设置 `train_on_prompt=false`、`mask_history=true`。历史用于条件输入，最后一条回答参与监督损失。
- 清理用户消息中的命令、代码和日志，构造用户表达续写目标。默认加入数量不超过回答样本的 30%。
- 统一消息按 ID 存储于 `corpus.json`，训练时导出展开后的 ShareGPT 样本。

历史回答被保留仅表示通过当前规则，用户偏好和事实正确性尚未得到逐条确认。首版无需人工清洗，自动结果可由用户进一步编辑。当前工作流执行第一轮 SFT，DPO、风格问卷及 Prompt 导出列在后续路线图中。

## 本地模型发现

自动扫描 Hugging Face 缓存、`~/models`、`~/MODELS`、当前目录 `models/`。支持通过配置或参数增加目录。

```bash
sfp discover --model-root /data/models
```

在 `workspace/settings.json` 设置 `model_roots`、`model` 和 `gpu` 后，后续命令可以复用。

```json
{
  "model_roots": ["/data/models"],
  "model": "/data/models/Qwen3-VL-4B-Instruct",
  "gpu": "0"
}
```

训练入口支持 Hugging Face 格式的 Qwen3 和 Qwen3-VL。配置、tokenizer 和所有权重分片需要完整。Qwen3-VL-Instruct 对应 `qwen3_vl_nothink`，Qwen3 对应 `qwen3_nothink`。其他架构、GGUF、Ollama blob 和仅有远程 API 的模型会给出相应的发现或加载限制。

## 第一轮训练预设

| 参数 | 默认值 |
| --- | --- |
| LoRA rank / target | 8 / q_proj,v_proj |
| 学习率 / 轮数 | 5e-5 / 3 |
| batch / 梯度累积 | 1 / 8 |
| cutoff_len | 4096 |
| 精度 | BF16 |
| 视觉塔与投影层 | 冻结 |
| 验证集 | 首版默认关闭 |

预设复用项目第一轮 SFT 的参数，效果和显存占用需要结合具体数据、模型和硬件判断。用户可显式调整。

```bash
sfp train --model /path/to/model --gpu 0 --epochs 2 --learning-rate 0.00002
```

每次生成独立运行目录，包含实际 `train.json` 配置、数据哈希、依赖版本、完整日志和 adapter。训练失败返回非零退出码，聊天只加载已完成的运行。

```bash
sfp chat --run /path/to/workspace/runs/RUN_ID --gpu 0 --compare
```

聊天默认贪心、重复惩罚 1.0、n-gram 限制 0、最多输出 2048 token。支持 `/clear` 和 `/exit`。停止原因区分 EOS 和输出上限；完整历史保留到模型上下文容量。

## 开发检查

```bash
python -m unittest discover -s tests -v
python -m sfp_rat --workspace /tmp/sfp-demo prepare --source doubao --path examples/demo_history.json
```

仓库仅提供人工构造的演示数据。工作目录、真实对话和权重不进入 Git。发布状态与已知限制见 [docs/release.md](docs/release.md)。

## 后续路线图

- 验证更多 Codex/OpenCode 日志版本与分支消息。
- 获取豆包真实数据样本后适配可靠的读取入口。
- 支持固定风格问卷和人工偏好采集。
- 集成 DPO，以及无需训练的风格 Prompt 导出。
- 支持更多模型训练配置和模型服务接入。

## 来源与许可

训练使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)、[Transformers](https://github.com/huggingface/transformers) 和 [PEFT](https://github.com/huggingface/peft)。用户语言清理逻辑来自本项目先前的 `build_joint_style_sft.py` 实验脚本。

项目代码采用 MIT。基础模型和第三方依赖遵循各自的许可证。
