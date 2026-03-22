# 使用QLoRA 微调 Qwen2-1.5B-Instruct

import torch
import json
from transformers import(
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,

)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset

#========================= 1. 配置参数========================
MODEL_PATH = "./models/Qwen2-1.5B-Instruct"
OUTPUT_DIR = "./output/qwen2-lora"
DATA_PATH = "./train_data.json"

#======================= 2. 加载数据===========================
print(" 加载训练数据...")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

def format_sample(sample): #将Alpaca 格式转为Qwen2 对话格式
    if sample["input"]:
        user_msg = f"{sample['instruction']}\n\n{sample['input']}"
    else:
        user_msg = sample["instruction"]

    text = (
        f"<|im_start|>system\n你是一个有用的AI助手。<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{sample['output']}<|im_end|>"
    )
    return text

# 转为Datadaset 格式
formatted_data = [{"text": format_sample(s)} for s in raw_data]
dataset = Dataset.from_list(formatted_data)
print(f" 数据集大小: {len(dataset)} 条")
print(f" 样本预览:\n{dataset[0]['text'][:200]}...")

#======================= 3. 量化配置===========================
# QLoRA 的Q 部分
bnb_config = BitsAndBytesConfig(
    load_in_4bit= True,                         #4bit量化加载
    bnb_4bit_quant_type="nf4",                  #NormalFloat4 量化类型
    bnb_4bit_compute_dtype = torch.float16,     #计算时用 FP16
    bnb_4bit_use_double_quant= True,            #双重量化， 进一步省显存
)

#======================= 4. 加载模型和分词器===========================
print(" 加载模型（4bit量化）...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token #设置padding token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config = bnb_config,
    device_map = "auto",
    trust_remote_code = True,
)

# 为量化训练做准备
model = prepare_model_for_kbit_training(model)
print(f"模型加载完成，显存占用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")

#======================= 5. LoRA 配置===========================
lora_config = LoraConfig(
    r = 16,
    lora_alpha = 32,    # LoRA缩放系数
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",  #FFN门控
        "up_proj",  #FFN上投影
        "down_proj",  #FFN下投影
    ],
    lora_dropout = 0.05,
    bias = "none",
    task_type = "CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

#======================= 6. 训练参数 ===========================
training_args = TrainingArguments(
    output_dir = OUTPUT_DIR,

    num_train_epochs = 10,  # 训练10轮

    # batch size
    per_device_train_batch_size = 2,
    gradient_accumulation_steps = 4,


    # 学习率
    learning_rate = 2e-4,
    lr_scheduler_type = "cosine",
    warmup_ratio = 0.1,

    # 精度和优化
    fp16 = True,
    optim = "paged_adamw_8bit",

    #日志和保存
    logging_steps = 1,
    save_strategy = "epoch",

    #其他
    max_grad_norm = 1.0,
    report_to = "none",
)

#======================= 7. 开始训练 ===========================
print(" 开始训练...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    args = training_args,
    max_seq_length = 512,
    dataset_text_field = "text",    #数据集中文本字段名
                                    # 请从数据集的 "text" 字段读取训练文本
)

# 训练
trainer.train()

#保存 LoRA 权重
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"\n 训练完成！LoRA 权重已保存到: {OUTPUT_DIR}")
        # 把显存数值转成 GB，且只显示小数点后两位
print(f" 显存峰值: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")

# 查看文件大小
import os
total_size = sum(
    os.path.getsize(os.path.join(OUTPUT_DIR, f))
    for f in os.listdir(OUTPUT_DIR)
)
print(f" LoRA 权重大小: {total_size:.1f} MB（对比原模型 ~3GB）")