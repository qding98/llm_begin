# task2_better_quantization.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import time

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 使用 bitsandbytes 的 4bit 量化（更好的精度保持）
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

print("加载 4bit 量化模型...")
model_4bit = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

def test_model(prompt):
    messages = [
        {"role": "system", "content": "你是一个有用的AI助手。"},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model_4bit.device)

    with torch.no_grad():
        outputs = model_4bit.generate(**model_inputs, max_new_tokens=64, do_sample=False)

    response = tokenizer.batch_decode(outputs[:, model_inputs.input_ids.shape[-1]:], skip_special_tokens=True)[0]
    return response

# 测试
test_prompts = [
    "用一句话解释什么是大模型。",
    "Python中列表和元组的区别是什么？",
]

for prompt in test_prompts:
    print(f"\n问题: {prompt}")
    print(f"回答: {test_model(prompt)}")
