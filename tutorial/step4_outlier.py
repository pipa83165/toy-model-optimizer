# -*- coding: utf-8 -*-
"""
Todolist 第 4 步:注入异常值实验 —— 全文最关键的一步。

运行:python tutorial/step4_outlier.py
完成标准:能用数据说出"一个异常值让其余 99.99% 的值的量化误差涨了多少倍",
并解释原因(缩放范围被撑大 → 量化档位大量空置 → 小值被压成零)。

直觉:absmax 的量化步长 = max(|X|)/127。步长由**最大值一个数**决定,
其余所有数只能被动接受这个步长。一个 -60 的异常值,会把本来 ~3.5/127
的精细步长撑大到 60/127 ≈ 0.47 —— 而正常值本身才 ±3.5!
"""
import torch
from quant import absmax_quantize, absmax_dequantize, mae

torch.manual_seed(0)

# 1) 一个正常范围(±3.5 以内)的随机张量,模拟正常的隐藏状态
x = torch.randn(10000).clamp(-3.5, 3.5)

x_q, s = absmax_quantize(x)
err_before = mae(x, absmax_dequantize(x_q, s))
print("=== 干净张量 ===")
print(f"  absmax = {x.abs().max():.2f}, 量化步长 = {1/s:.4f}, MAE = {err_before:.5f}")

# 2) 手动注入一个异常值(论文在 6.7B 模型里观察到的幅度就是几十这个量级)
x_dirty = x.clone()
x_dirty[0] = -60.0

x_q2, s2 = absmax_quantize(x_dirty)
x_dq2 = absmax_dequantize(x_q2, s2)

# 关键:只统计其余 9999 个"正常值"的误差 —— 异常值自己量化得挺准,
# 受害的是别人
err_after = mae(x_dirty[1:], x_dq2[1:])

print("\n=== 注入一个 -60 之后 ===")
print(f"  absmax = 60.00, 量化步长 = {1/s2:.4f}  (被撑大 {s/s2:.0f} 倍)")
print(f"  正常值的 MAE = {err_after:.5f}")
print(f"\n  >>> 1 个异常值(占比 0.01%)让其余 99.99% 的值误差涨了 "
      f"{err_after/err_before:.1f} 倍 <<<")

# 3) 解释"为什么":看档位利用率
used_levels = x_q2[1:].unique().numel()
print("\n=== 原因:量化档位大量空置 ===")
print(f"  正常值 ±3.5 在新步长下只能落进 ±{int(3.5 * s2)} 号档位,")
print(f"  即 255 个档位里只用到了 {used_levels} 个,其余全部空置。")
zeros = (x_q2[1:] == 0).float().mean()
print(f"  被直接压成 0 档的正常值占比:{zeros:.1%}"
      f"(步长 0.47,凡是 |x|<0.24 的值全部归零)")
