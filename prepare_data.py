# Alpaca 格式的训练数据
import json

# 训练样本（小基数）
train_data = [
    { 
        "instruction": "介绍一下python语言",
        "input": "",
        "output": "Python是一种解释型、面向对象的高级编程语言。它由Guido van Rossum于1991年创建。Python以其简洁清晰的语法著称，非常适合初学者入门。它广泛应用于Web开发、数据科学、人工智能、自动化脚本等领域。"
    },

    {
        "instruction": "请解释什么是机器学习",
        "input": "",
        "output": "机器学习是人工智能的一个子领域，它让计算机能够从数据中自动学习和改进，而无需被明确编程。核心思想是通过算法分析数据、识别模式，并基于这些模式做出预测或决策。常见的类型包括监督学习、无监督学习和强化学习。"
    },
    {
        "instruction": "用简单的话解释以下概念",
        "input": "梯度下降",
        "output": "想象你站在山顶，蒙着眼睛要走到山谷最低点。你的策略是：用脚感受地面的坡度，然后朝着最陡的下坡方向走一小步。重复这个过程，你最终就能到达谷底。这就是梯度下降——沿着函数下降最快的方向，一步步找到最小值。"
    },
    {
        "instruction": "写一个冒泡排序的Python代码",
        "input": "",
        "output": "```python\ndef bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr\n\n# 测试\nprint(bubble_sort([64, 34, 25, 12, 22, 11, 90]))\n```"
    },
    {
        "instruction": "翻译成英文",
        "input": "大语言模型正在改变世界",
        "output": "Large language models are changing the world."
    },
    {
        "instruction": "这段代码有什么bug？",
        "input": "def add(a, b):\n    return a - b",
        "output": "这个函数名叫add（加法），但实际执行的是减法操作(a - b)。应该将 return a - b 改为 return a + b。"
    },
    {
        "instruction": "解释LoRA微调的原理",
        "input": "",
        "output": "LoRA(Low-Rank Adaptation)的核心思想是：预训练模型的权重矩阵在微调时的变化是低秩的。因此不需要更新整个权重矩阵W，而是将更新分解为两个小矩阵B和A的乘积：ΔW = B×A，其中B的维度是d×r，A的维度是r×d，r远小于d。这样需要训练的参数量大幅减少，同时保持了不错的微调效果。"
    },
    {
        "instruction": "给我讲一个关于程序员的笑话",
        "input": "",
        "output": "一个程序员去面试，面试官问：你有什么特长？程序员说：我特别擅长找bug。面试官说：能举个例子吗？程序员看了看面试官的代码说：你这个公司就是个bug。"
    },
    {
        "instruction": "什么是Transformer架构？",
        "input": "",
        "output": "Transformer是2017年Google在《Attention Is All You Need》论文中提出的神经网络架构。它的核心创新是自注意力机制(Self-Attention)，能够让模型在处理序列中的每个位置时，同时关注序列中的所有其他位置。相比之前的RNN/LSTM，Transformer可以并行计算，训练效率大幅提高。GPT、BERT、Qwen等大模型都基于Transformer架构。"
    },
    {
        "instruction": "把以下内容总结成一句话",
        "input": "深度学习是机器学习的一个分支，它使用多层神经网络来学习数据的层次化表示。深度学习在图像识别、自然语言处理、语音识别等领域取得了突破性进展。它的成功主要得益于大规模数据、强大的计算能力和算法的改进。",
        "output": "深度学习是利用多层神经网络从大规模数据中自动学习特征表示的机器学习方法，在视觉、语言和语音等领域表现出色。"
    },

]

#保存为json文件
with open("train_data.json", "w", encoding = "utf-8") as f:
    json.dump(train_data, f, ensure_ascii = False, indent = 2)

print(f" 已生成 {len(train_data)} 条训练数据 -> train_data.json")

# 预览数据格式化后
def format_alpaca(sample):
    # 将Alpaca格式转换为 Qwen2模板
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

print("\n 格式化预览（第一条数据）：")
print("=" * 50)
print(format_alpaca(train_data[0]))