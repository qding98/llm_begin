# task1_model_intro.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 1. 指定模型 ID (0.5B 版本)
model_id = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"正在下载并加载 {model_id} ...")
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 2. 加载模型
# 0.5B 模型非常小，fp32 也就占用 2GB 内存左右，CPU 毫无压力
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

# 3. 打印模型架构 (这是作业要求的核心：熟悉结构)
# 你会看到 Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding 等组件
print(model)

# 4. 简单测试
print("正在测试推理...")
messages = [
    {"role": "system", "content": "你是一个有用的AI助手。"},
    {"role": "user", "content": "用一句话解释什么是大模型。"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt")

generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=50)
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print("\n回答:", response)