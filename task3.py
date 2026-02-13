import sys
import torch
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, TaskType

print("脚本开始执行...", flush=True)
sys.stdout.flush()

# ===========================
# 1. 配置与加载
# ===========================
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
output_model_path ="./output/"
output_model_file = "qwen0.5B_glaive.pt" # 最终保存的文件名

print(f"1. 正在加载模型: {model_id} ...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
# Qwen 的 pad token 处理
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 加载基座模型 (FP32)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

# ===========================
# 2. 准备 Glaive 数据集
# ===========================
print("2. 正在加载并处理 Glaive 数据集 (仅取前200条以适应CPU)...")

# 加载数据集 (如果你网络不好，可能需要魔法，或者手动下载放到本地)
# split="train[:200]" 意思是只取前200条，这对 CPU 演示至关重要！
dataset = load_dataset("glaiveai/glaive-function-calling-v2", split="train[:200]")

def format_glaive(example):
    # Glaive 的数据格式通常包含 system 和 chat
    #我们需要把它转换成 Qwen 的对话格式
    # 注意：这里简化处理，将 system 和 user 拼在一起作为输入
    
    system_prompt = example.get('system', "You are a helpful assistant.")
    chat_history = example.get('chat', "")
    
    # 简单的文本拼接，实际工程中需要更复杂的解析来分离 User/Assistant
    # 为了作业流程跑通，我们构建一个简单的 Prompt
    text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{chat_history}<|im_end|>\n<|im_start|>assistant\n"
    
    # Tokenize
    tokenized = tokenizer(
        text, 
        max_length=256, # 限制长度以节省内存
        truncation=True, 
        padding="max_length"
    )
    
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_ds = dataset.map(format_glaive)

# ===========================
# 3. LoRA 微调配置
# ===========================
print("3. 配置 LoRA...")
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.01,
    bias="none",
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ===========================
# 4. 开始训练
# ===========================
print("4. 开始 CPU 微调 (请耐心等待)...")
args = TrainingArguments(
    output_dir="./temp_output",
    per_device_train_batch_size=2, 
    gradient_accumulation_steps=4,
    # max_steps 比 num_epochs 更适合 CPU 演示，跑 20 步稍微学点东西即可
    max_steps=30, 
    learning_rate=3e-4,
    logging_steps=5,
    use_cpu=True,
    save_strategy="no" # 演示过程不保存中间 checkpoint 节省空间
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

trainer.train()

# ===========================
# 5. 合并、量化与保存 (核心步骤)
# ===========================
print("5. 正在合并权重并进行量化...")

# 5.1 合并 LoRA 到基座
model = model.merge_and_unload()

# 5.2 动态量化 (FP32 -> INT8)
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# 5.3 保存整个模型对象
# 这样在任务 4/5 中就不需要重新定义结构，直接 load 即可
print(f"6. 正在保存到 {output_model_file} ...")
torch.save(model, output_model_path+output_model_file)

print("大功告成！你现在可以使用这个 .pt 文件进行任务 4 和 5 了。")