from huggingface_hub import snapshot_download
import os

# 设置代理
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

# 下载模型到本地
model_path = snapshot_download(
    repo_id="Qwen/Qwen2-1.5B-Instruct",
    local_dir="./models/Qwen2-1.5B-Instruct",
    # 如果网速慢，可以排除一些不需要的文件
    ignore_patterns=["*.gguf", "*.md"],
)
print(f"模型下载完成: {model_path}")