import sys
import streamlit as st
import torch
from transformers import AutoTokenizer

print("脚本开始执行...", flush=True)
sys.stdout.flush()
# 设置页面
st.set_page_config(page_title="Glaive 微调版 Qwen")
st.title("🤖 Qwen-0.5B (int_8量化版)")

# 加载我们自己保存的模型
@st.cache_resource
def load_my_model():
    print("正在加载本地量化模型...")
    # 直接加载完整模型对象（task3.py 保存的是整个模型）
    model = torch.load("qwen_glaive_quantized.pt", map_location="cpu", weights_only=False)
    model.eval()

    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return tokenizer, model

tokenizer, model = load_my_model()

# 聊天界面逻辑
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("尝试让模型调用工具..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        # 构建 prompt
        inputs = tokenizer.apply_chat_template(
            st.session_state.messages, 
            tokenize=True, 
            add_generation_prompt=True, 
            return_tensors="pt"
        )
        
        with st.spinner("微调后的模型正在思考..."):
            with torch.no_grad():
                outputs = model.generate(inputs, max_new_tokens=128)
            
            # 解码 (去掉输入的长度)
            generated_ids = outputs[0][len(inputs[0]):]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True)
            
        st.write(response)
        st.session_state.messages.append({"role": "assistant", "content": response})