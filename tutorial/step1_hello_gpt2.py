# -*- coding: utf-8 -*-
"""
Todolist 第 1 步:环境准备 —— 加载 GPT-2 (124M) 并跑通一次文本生成。

运行:python tutorial/step1_hello_gpt2.py
完成标准:model.generate() 输出连贯文本。

首次运行会从 HuggingFace 下载约 500MB 的权重,之后走本地缓存。
"""
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__}, device = {device}")

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()

# 顺便认识一下我们后面要量化的对象:GPT-2 的"线性层"其实是 Conv1D
# (transformers 的历史遗留命名,本质就是 y = x @ W + b,W 形状 [in, out])
n_params = sum(p.numel() for p in model.parameters())
print(f"参数量: {n_params/1e6:.0f}M")
print("一个 transformer block 的结构:")
print(model.transformer.h[0])

prompt = "The history of computing began with"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,          # 贪心解码,结果可复现
        pad_token_id=tokenizer.eos_token_id,
    )

print("\n=== 生成结果 ===")
print(tokenizer.decode(out[0]))
print("\n✓ 如果上面是一段连贯的英文,第 1 步完成。")
