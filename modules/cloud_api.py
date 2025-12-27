#调用云端API
import os
from openai import OpenAI
import requests  

# 配置你的 API Key 和 Base URL
# API_KEY = "sk-026094e6211d46b3b28110d6021bc59b"
# BASE_URL = "https://api.deepseek.com" # 或者其他云端地址
client = OpenAI(
    #api_key=os.environ.get('sk-026094e6211d46b3b28110d6021bc59b'),
    api_key="sk-026094e6211d46b3b28110d6021bc59b",
    base_url="https://api.deepseek.com")

def classify_document(text_snippet, topics):
    """调用云端 API 对文献进行分类"""
    prompt = f"""
    你是一个文献管理助手。请根据以下文献摘要内容，将其归类到提供的候选主题中。
    候选主题: {topics}
    文献摘要内容: {text_snippet[:1000]} 

    只需返回最匹配的一个主题名称。
    """
    try:
        response = client.chat.completions.create(
            model="deepseek-chat", # 根据你的服务商更改模型名
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"API调用失败: {e}")
        return "Uncategorized"
    

def get_llm_response(prompt, model="deepseek-chat"):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"大模型调用失败: {e}")
        return "Error"