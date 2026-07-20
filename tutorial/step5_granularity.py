# -*- coding: utf-8 -*-
"""
Todolist 第 5 步:验证按行/按列量化的局限(对应论文 4.3 节)。

运行:python tutorial/step5_granularity.py
完成标准:理解为什么逐行量化救不了列方向的异常值。

背景:论文观察到,大模型的异常值集中在隐藏状态的少数**特征维度**上。
隐藏状态矩阵 X 的形状是 [token 数, 特征维度],所以异常值集中在某几**列**,
并且几乎每一行(每个 token)在这几列上都有异常值。
"""
import torch

torch.manual_seed(0)


def quant_dequant(x: torch.Tensor, dim=None) -> torch.Tensor:
    """absmax 模拟量化(量化后立刻反量化),支持三种粒度:
    dim=None 逐张量;dim=1 逐行(每行一个 scale);dim=0 逐列。
    """
    if dim is None:
        absmax = x.abs().max()
    else:
        absmax = x.abs().amax(dim=dim, keepdim=True)  # 沿 dim 归约
    scale = 127.0 / absmax
    return (x * scale).round().clamp(-127, 127) / scale


# 构造矩阵:512 个 token × 128 个特征维度,正常值在 ±3.5 内
X = torch.randn(512, 128).clamp(-3.5, 3.5)

# 异常值集中在第 42 列(模拟一个异常特征维度):整列都是大数
OUTLIER_COL = 42
X[:, OUTLIER_COL] = torch.randn(512) * 5 - 55   # 大约 -70 ~ -40

# 只统计"正常值"(排除异常列)的误差
normal = torch.ones(128, dtype=torch.bool)
normal[OUTLIER_COL] = False

print("异常值集中在第 42 列,幅度 ~ -55。三种量化粒度下,正常值的 MAE:\n")
for name, dim in [("逐张量 (per-tensor)", None),
                  ("逐行   (per-row)  ", 1),
                  ("逐列   (per-col)  ", 0)]:
    X_dq = quant_dequant(X, dim=dim)
    err = (X[:, normal] - X_dq[:, normal]).abs().mean()
    print(f"  {name}: MAE = {err:.5f}")

print("""
=== 解读 ===
· 逐张量:整个矩阵共享一个 scale,被异常列撑爆 —— 最差。
· 逐行:  每个 token 一个 scale,但**每一行都包含第 42 列的异常值**,
          所以每一行的 scale 还是被撑爆 —— 几乎没有改善!
· 逐列:  异常值被隔离在自己那一列里,用自己的 scale,
          其他 127 列完全不受影响 —— 误差回到干净水平。

=== 那为什么不直接用逐列量化? ===
矩阵乘 Y = X @ W 里,int8 内核要求 scale 沿"内积维度"保持一致才能
在乘完之后统一反量化:X 只能逐行(每个 token 一个 scale)、
W 只能逐列(每个输出通道一个 scale)。
对 X 做逐列量化,scale 会卡在内积求和的中间,int8 累加就做不成了。

而异常值恰恰长在 X 的列上 —— 逐行救不了,逐列又不被矩阵乘允许。
唯一的出路:把这几列**拆出来**单独用 FP16 算,其余部分照常 int8。
这就是 LLM.int8() 混合精度分解存在的理由(第 7 步实现它)。
""")
