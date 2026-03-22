# 微调前测试原始模型的表现

# 核心逻辑：遍历测试问题 → 构建标准化对话格式 → 分词转张量 → 模型生成回答 → 提取并解码回答 → 打印结果；
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./models/Qwen2-1.5B-Instruct"

print("正在加载模型...")
tokenizer = AutoTokenizer.from_pretrained(model_path) #将文本转换为模型能理解的数字编码
model = AutoModelForCausalLM.from_pretrained( #基于前文预测下一个 token
    model_path,
    torch_dtype = "auto",
    device_map = "auto" #自动分配到GPU 
)

print(" 模型加载完成！ ")

    #测试问题生成
test_questions = [
    "介绍一下python语言",
    "给我讲一个关于程序员的笑话",
    "用简单的话解释梯度下降",
]

for q in test_questions:
    messages = [ #为每个问题构建一个对话格式的消息列表
        {"role": "system", "content": "你是一个有用的AI助手。"}, # 设置AI助手的角色和身份
        {"role": "user", "content": q}
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize = False, add_generation_prompt = True
    )

    inputs = tokenizer([text], return_tensors = "pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens = 200,
        temperature = 0.7,
        top_p = 0.9,
    )

    generated = outputs[0][inputs.input_ids.shape[-1]:]
    response = tokenizer.decode(generated, skip_special_token = True)

    print(f"\n{'='*50}")
    print(f"问题：{q}")
    print(f"回答：{response}")

print(f"\n{'='*50}")
print(" 记住这些回答， 微调后我们再对比！")