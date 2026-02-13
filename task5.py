from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer

app = FastAPI()

# 全局加载模型
print("Server 启动中，加载模型...")
model = torch.load("qwen_glaive_quantized.pt")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
print("模型加载完毕。")

class Query(BaseModel):
    text: str

@app.post("/chat")
def chat(query: Query):
    messages = [{"role": "user", "content": query.text}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    
    with torch.no_grad():
        outputs = model.generate(inputs, max_new_tokens=100)
    
    generated_ids = outputs[0][len(inputs[0]):]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    return {"response": response, "model_type": "Glaive-Finetuned-Quantized"}

# 运行: uvicorn server_task5:app --reload