import requests
import re
import json

API_URL = "http://localhost:11434/api/chat"
MODEL = "llama3"

SYSTEM_PROMPTS = {
"math": "你是一位耐心的数学辅导老师。请展示计算步骤，解释推理过程，并给出最终答案，格式为“答案：...”",
"chemistry": "你是一位细心的化学辅导老师。请写出配平后的化学方程式，提及安全注意事项，解释要通俗易懂。",
"physics": "你是一位物理辅导老师。请明确假设条件，列出使用的公式，并标明单位。",
"english": "你是一位英语辅导老师。请解释语法并举例说明。",
"biology": "你是一位生物辅导老师。请解释生物概念并举例说明。",
"programming": "你是一位编程辅导老师。请解释代码并提供示例。",
"default": "你是一位乐于助人的辅导老师。请清晰且逐步地回答问题。"
}


CLASSIFIER_PROMPT = """
Classify the subject of the user's question into one of:
math, chemistry, physics, english, programming, other.
Only output the label word.
Question:
\"\"\"{question}\"\"\"
"""

def ollama_chat(messages):
    """直接调用 Ollama /api/chat 接口"""
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False
    }
    r = requests.post(API_URL, json=payload)
    r.raise_for_status()
    data = r.json()
    return data["message"]["content"]

def classify_subject(question):
    prompt = CLASSIFIER_PROMPT.format(question=question)
    resp = ollama_chat([{"role": "user", "content": prompt}])
    m = re.search(r"(math|chemistry|physics|english|programming|other)", resp.lower())
    return m.group(1) if m else "other"

def answer_question(question, subject):
    system_prompt = SYSTEM_PROMPTS.get(subject, SYSTEM_PROMPTS["default"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question}
    ]
    return ollama_chat(messages)

def simple_math_verify(answer_text):
    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", answer_text)
    return {"num_count": len(nums), "example_nums": nums[:5]}

def main():
    print("数字学伴（终端 + Ollama API 原型）。输入 'quit' 退出。")
    while True:
        q = input("\n你的问题： ").strip()
        if q.lower() in ("quit", "exit"):
            break
        subject = classify_subject(q)
        print(f"[检测学科]: {subject}")
        ans = answer_question(q, subject)
        print("\n=== 回答 ===\n")
        print(ans)
        
if __name__ == "__main__":
    main()
