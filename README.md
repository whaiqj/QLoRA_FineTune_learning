# QLoRA 微调 Qwen2-1.5B-Instruct

基于 QLoRA（4-bit 量化 + LoRA）在消费级显卡上微调 Qwen2-1.5B-Instruct 大语言模型的完整实践项目。

## 项目简介

本项目演示如何使用 QLoRA 技术，在仅 **8GB 显存**的显卡（如 RTX 4060）上对 Qwen2-1.5B-Instruct 进行有监督微调（SFT），使模型学习特定领域的对话能力。

核心技术：
- **4-bit NF4 量化**：通过 `bitsandbytes` 将模型压缩到约 1GB 显存
- **LoRA 低秩适配**：只训练约 0.44% 的参数，大幅降低计算成本
- **SFTTrainer**：使用 `trl` 库进行高效监督微调

## 硬件要求

| 项目 | 最低配置 | 推荐配置 |
|------|----------|----------|
| GPU 显存 | 6GB | 8GB（RTX 4060） |
| 内存 | 16GB | 32GB |
| 磁盘空间 | 10GB | 20GB |

> 本项目在 RTX 4060 8GB 上验证通过，显存峰值约 5~6GB。

## 环境安装

### 1. 安装 PyTorch（含 CUDA）

前往 [PyTorch 官网](https://pytorch.org/get-started/locally/) 根据你的 CUDA 版本选择安装命令，例如：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 3. 验证环境

```bash
python check_env.py
```

## 快速开始

按以下顺序依次执行：

```bash
# 步骤 1：下载基础模型（需要能访问 HuggingFace，约 3GB）
python download_model.py

# 步骤 2：（可选）生成示例数据集，若已有 train_data.json 可跳过
# python prepare_data.py

# 步骤 3：测试微调前的模型效果
python test_before.py

# 步骤 4：开始 QLoRA 微调训练
python train.py

# 步骤 5：测试微调后的模型效果
python test_after.py
```

## 训练数据格式

数据集采用 **Alpaca 格式**，存放于 `train_data.json`，每条样本结构如下：

```json
{
    "instruction": "介绍一下Python语言",
    "input": "",
    "output": "Python是一种解释型、面向对象的高级编程语言..."
}
```

训练时会自动转换为 Qwen2 的 ChatML 格式：

```
<|im_start|>system
你是一个有用的AI助手。<|im_end|>
<|im_start|>user
介绍一下Python语言<|im_end|>
<|im_start|>assistant
Python是一种解释型、面向对象的高级编程语言...<|im_end|>
```

## 关键训练参数

| 参数 | 值 | 说明 |
|------|----|------|
| LoRA Rank (r) | 16 | 低秩矩阵的秩 |
| LoRA Alpha | 32 | 缩放系数（alpha/r = 2） |
| LoRA Dropout | 0.05 | 防止过拟合 |
| 量化方式 | NF4 4-bit | 双重量化，省显存 |
| 训练轮数 | 10 | epochs |
| 学习率 | 2e-4 | cosine 调度 |
| 批大小 | 2 × 4 梯度累积 = 8 | 等效批大小 |
| 优化器 | paged_adamw_8bit | 省显存优化器 |
| 目标模块 | q/k/v/o_proj, gate/up/down_proj | 注意力 + FFN 全覆盖 |

## 目录结构

```
QLoRA_finetune/
├── models/                     # 基础模型（需自行下载，已在 .gitignore 中排除）
│   └── Qwen2-1.5B-Instruct/
├── output/                     # 训练输出（已在 .gitignore 中排除）
│   └── qwen2-lora/             # LoRA 权重和 checkpoints
├── check_env.py                # 检查硬件和依赖环境
├── download_model.py           # 下载 Qwen2-1.5B-Instruct 模型
├── prepare_data.py             # 生成示例训练数据
├── train_data.json             # 训练数据集（Alpaca 格式）
├── train.py                    # QLoRA 微调主脚本
├── test_before.py              # 微调前模型测试
├── test_after.py               # 微调后模型测试（加载 LoRA 权重）
├── requirements.txt            # Python 依赖
└── 大模型微调训练day3.md        # 详细中文教程
```

## 常见问题

**Q: 显存不足怎么办？**
A: 尝试减小 `per_device_train_batch_size` 为 1，或减小 `max_seq_length` 为 256。

**Q: 在国内无法下载模型？**
A: 在 `download_model.py` 中将镜像源改为 `https://hf-mirror.com`，或使用魔搭社区（ModelScope）下载。

**Q: LoRA 权重如何分享？**
A: 推荐上传到 [HuggingFace Hub](https://huggingface.co/)，LoRA 权重通常只有几十 MB。

## 参考资料

- [QLoRA 原论文](https://arxiv.org/abs/2305.14314)
- [PEFT 库文档](https://huggingface.co/docs/peft)
- [Qwen2 模型主页](https://huggingface.co/Qwen/Qwen2-1.5B-Instruct)
- [TRL SFTTrainer 文档](https://huggingface.co/docs/trl/sft_trainer)
