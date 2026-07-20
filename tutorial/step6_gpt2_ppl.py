# -*- coding: utf-8 -*-
"""
Todolist 第 6 步:量化 GPT-2 所有线性层权重,对比困惑度(PPL)。

运行:python tutorial/step6_gpt2_ppl.py
完成标准:得到自己的"迷你 Table 1"—— FP32 基线、absmax、zeropoint 各一行。

"模拟量化":量化后立刻反量化,把有损的 FP32 权重塞回模型。
模型算的还是 FP32 矩阵乘,但权重已经带上了量化误差 —— 这足以观察
精度影响,而不用写 Int8 矩阵乘内核。
"""
import torch
from transformers.pytorch_utils import Conv1D

from quant import (absmax_quantize, absmax_dequantize,
                   zeropoint_quantize, zeropoint_dequantize)
from gpt2_utils import load_gpt2, perplexity

torch.manual_seed(0)


def collect_linear_layers(model):
    """GPT-2 的"线性层"是 Conv1D(c_attn/c_proj/c_fc,本质 y = x@W + b)。

    注意:不碰 lm_head —— 它的权重和词嵌入 wte 是共享(tied)的,
    量化它等于把嵌入表也改了,而且论文量化的也是 transformer 内部的线性层。
    """
    return [(name, m) for name, m in model.named_modules() if isinstance(m, Conv1D)]


# ---- 三种"模拟量化"策略:输入权重张量,返回带量化误差的权重 ----

def sim_absmax(w):
    q, s = absmax_quantize(w)
    return absmax_dequantize(q, s)

def sim_zeropoint(w):
    q, s, zp = zeropoint_quantize(w)
    return zeropoint_dequantize(q, s, zp)

def sim_absmax_percol(w):
    # 加餐:逐输出通道(Conv1D 权重形状 [in, out],即逐列)的 absmax。
    # 这就是论文里的 vector-wise 粒度,呼应第 5 步的结论。
    scale = 127.0 / w.abs().amax(dim=0, keepdim=True)
    return (w * scale).round().clamp(-127, 127) / scale


if __name__ == "__main__":
    model, tokenizer = load_gpt2()
    layers = collect_linear_layers(model)
    print(f"共找到 {len(layers)} 个线性层(12 层 x 4 个:c_attn/c_proj/c_fc/c_proj)\n")

    # 备份原始权重,每测完一种方法就恢复,保证各行互不污染
    backup = {name: m.weight.data.clone() for name, m in layers}

    methods = [
        ("FP32 基线",           None),
        ("absmax   (逐张量)",   sim_absmax),
        ("zeropoint(逐张量)",   sim_zeropoint),
        ("absmax   (逐列,加餐)", sim_absmax_percol),
    ]

    print(f"{'方法':<24}{'PPL':>10}")
    print("-" * 34)
    for name, fn in methods:
        if fn is not None:
            with torch.no_grad():
                for lname, m in layers:
                    m.weight.data = fn(backup[lname])
        ppl = perplexity(model, tokenizer)
        print(f"{name:<24}{ppl:>10.3f}")
        # 恢复原始权重
        with torch.no_grad():
            for lname, m in layers:
                m.weight.data = backup[lname].clone()

    print("""
=== 解读你的迷你 Table 1 ===
· 权重分布近似零均值对称,所以 absmax 和 zeropoint 差距不大
  (zeropoint 的优势要在非对称分布上才明显,回看第 3 步)。
· 逐列粒度通常比逐张量更好:每个输出通道用自己的 scale。
· GPT-2 只有 124M,权重里没有极端异常值,所以量化后 PPL 劣化有限。
  真正的灾难发生在 >6.7B 模型的**激活值**上 —— 第 7 步模拟这件事。
""")
