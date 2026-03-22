import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_PATH = "./models/Qwen2-1.5B-Instruct"
LORA_PATH = "./output/qwen2-lora"

# 加载基座模型
print("加载基座模型...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit = True,
    bnb_4bit_quant_type = "nf4",
    bnb_4bit_compute_dtype= torch.float16,
    bnb_4bit_use_double_quant = True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config = bnb_config,
    device_map = "auto",
)

# 加载LoRA权重
print("加载LORA权重...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()
print(" 模型加载完成")

# 用之前的问题测试
test_questions = [
    "介绍一下Python语言",
    "给我讲一个关于程序员的笑话",
    "用简单的话解释梯度下降",
]

for q in test_questions:
    messages = [
        {"role": "system", "content": "你是一个有用的AI助手。"},
        {"role": "user", "content": q}
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt = True
    )

    inputs = tokenizer([text], return_tensors = "pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.9,
        )
    
    generated = outputs[0][inputs.input_ids.shape[-1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    
    print(f"\n{'='*50}")
    print(f"问题: {q}")
    print(f"回答: {response}")
