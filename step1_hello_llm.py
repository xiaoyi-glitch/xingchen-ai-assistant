"""
台阶 1：用 Python 调用大模型 API，并统计 Token 消耗
知识点（面试高频）：
1. 为什么用 openai 库能调国内大模型？因为国内主流平台（硅基流动/DeepSeek/阿里云百炼）都兼容 OpenAI 接口协议，只需改 base_url 和 api_key。
2. 为什么 API Key 要放 .env 里？防止密钥硬编码进代码后误传 GitHub 导致盗刷（.gitignore 会忽略 .env）。
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. 从 .env 文件加载密钥（不会暴露在代码里）
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
base_url = os.getenv("DEEPSEEK_BASE_URL")
model_name = os.getenv("CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct")

if not api_key or "在这里粘贴" in api_key:
    raise ValueError("请先打开同目录下的 .env 文件，把你的硅基流动 API Key 填进去！")

# 2. 初始化客户端
client = OpenAI(api_key=api_key, base_url=base_url)

# 3. 发送对话请求（和你在 Dify 里配 SYSTEM + USER + Temperature 完全对应！）
response = client.chat.completions.create(
    model=model_name,
    temperature=0.1,  # 严谨模式，减少幻觉
    messages=[
        {"role": "system", "content": "你是星辰科技有限公司的智能助手，回答简洁专业。"},
        {"role": "user", "content": "你好！请用一句话介绍什么是 RAG（检索增强生成）？"},
    ],
)

# 4. 打印回复和 Token 统计（图 3 JD 明确提到过 Token 统计！）
reply = response.choices[0].message.content
usage = response.usage

print("=== 大模型回复 ===")
print(reply)
print("\n=== Token 消耗统计 ===")
print(f"输入 Token: {usage.prompt_tokens}")
print(f"输出 Token: {usage.completion_tokens}")
print(f"总计 Token: {usage.total_tokens}")
