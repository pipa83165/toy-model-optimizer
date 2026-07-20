# -*- coding: utf-8 -*-
"""第 6、7 步共用的小工具:加载 GPT-2、算困惑度。"""
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 用一段固定文本测困惑度,保证结果可复现、无需下载数据集。
# (正经复现应该用 WikiText-2 等标准数据集,这里为教学从简。)
EVAL_TEXT = (
    "The development of programmable machines transformed nearly every "
    "branch of science and industry during the twentieth century. Early "
    "computers filled entire rooms and consumed enormous amounts of power, "
    "yet they could perform only a few thousand operations per second. "
    "As transistors replaced vacuum tubes and integrated circuits replaced "
    "individual transistors, machines became smaller, faster, and far more "
    "reliable. By the 1970s, a single chip could hold thousands of logic "
    "gates, and by the 1990s, millions. This exponential growth in "
    "computing power enabled new fields of research, from numerical "
    "weather prediction to computational biology. Software grew alongside "
    "hardware: operating systems coordinated shared resources, compilers "
    "translated human-readable languages into machine instructions, and "
    "networks allowed distant machines to exchange information in "
    "milliseconds. Today, statistical models trained on large collections "
    "of text can translate languages, answer questions, and generate "
    "coherent prose. Understanding how these systems can be made smaller "
    "and cheaper to run, without losing accuracy, has become one of the "
    "central engineering challenges of modern machine learning."
)


def load_gpt2():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE).eval()
    return model, tokenizer


@torch.no_grad()
def perplexity(model, tokenizer, text: str = EVAL_TEXT) -> float:
    """PPL = exp(平均每 token 的交叉熵损失)。越低越好。

    传 labels=input_ids 时,transformers 内部会自动做"预测下一个 token"
    的错位对齐并返回平均交叉熵。
    """
    enc = tokenizer(text, return_tensors="pt").to(DEVICE)
    out = model(**enc, labels=enc["input_ids"])
    return torch.exp(out.loss).item()
