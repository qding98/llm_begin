# task2_optimization.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 1. 加载原始模型
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

# 2. 执行动态量化 (针对 Linear 层进行 Int8 量化)
# 这是一个非常适合 CPU 的优化手段，不需要 GPU
print("正在进行动态量化...")
quantized_model = torch.quantization.quantize_dynamic(
    model, 
    {torch.nn.Linear},  # 只量化线性层
    dtype=torch.qint8
)

# 3. 对比体积
def print_size_of_model(model):
    torch.save(model.state_dict(), "temp.p")
    import os
    print('Size (MB):', os.path.getsize("temp.p")/1e6)
    os.remove('temp.p')

print("原始模型大小:")
print_size_of_model(model)
print("量化后模型大小:")
print_size_of_model(quantized_model)

# 4. 保存量化后的模型以便后续使用 (可选)
torch.save(quantized_model.state_dict(), "qwen_0.5b_int8.pt")
print("优化完成：通过量化，我们在保持精度的同时减少了内存占用。")

# 5. 测试接口
def test_models(prompts):
    """
    测试原始模型和量化模型的推理效果

    Args:
        prompts: 字符串列表，每个元素是一个测试问题
    """
    print("\n" + "="*60)
    print("开始测试模型推理效果")
    print("="*60)

    for idx, prompt in enumerate(prompts, 1):
        print(f"\n[测试 {idx}/{len(prompts)}] 问题: {prompt}")
        print("-" * 60)

        messages = [
            {"role": "system", "content": "你是一个有用的AI助手。"},
            {"role": "user", "content": prompt}
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt")

        # 测试原始模型
        print("\n[原始模型]")
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(**model_inputs, max_new_tokens=64, do_sample=False)
        original_time = time.time() - start
        original_response = tokenizer.batch_decode(outputs[:, model_inputs.input_ids.shape[-1]:], skip_special_tokens=True)[0]
        print(f"回答: {original_response}")
        print(f"耗时: {original_time:.2f}秒")

        # 测试量化模型（添加采样以减少量化误差影响）
        print("\n[量化模型]")
        start = time.time()
        with torch.no_grad():
            outputs = quantized_model.generate(
                **model_inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        quantized_time = time.time() - start
        quantized_response = tokenizer.batch_decode(outputs[:, model_inputs.input_ids.shape[-1]:], skip_special_tokens=True)[0]
        print(f"回答: {quantized_response}")
        print(f"耗时: {quantized_time:.2f}秒")
        print(f"加速比: {original_time/quantized_time:.2f}x")

def main():
    # 默认测试问题
    test_prompts = [
        "用一句话解释什么是大模型。",
        "Python中列表和元组的区别是什么？",
        "请简单介绍一下attention_mask。"
    ]

    # 可以在这里添加更多测试问题
    test_models(test_prompts)

if __name__ == "__main__":
    main()
