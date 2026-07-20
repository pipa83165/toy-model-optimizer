# 教学代码:LLM.int8() 玩具量化器

对应根目录 README 的 todolist,每一步一个可独立运行的脚本。
环境:Python 3.10 + PyTorch ≥ 2.0 + transformers ≥ 4.30(见 `environment.yml`)。

**建议按顺序做**,每个脚本都在输出里回答该步的"完成标准"。

| Todolist | 文件 | 运行 | 需要下载 GPT-2 |
|---|---|---|---|
| 1. 环境准备 | `step1_hello_gpt2.py` | `python step1_hello_gpt2.py` | 是 (~500MB) |
| 2. absmax 量化 | `quant.py` | `python quant.py` | 否 |
| 3. zeropoint 量化 | `quant.py`(同上) | 同上 | 否 |
| 4. 注入异常值 | `step4_outlier.py` | `python step4_outlier.py` | 否 |
| 5. 行/列量化局限 | `step5_granularity.py` | `python step5_granularity.py` | 否 |
| 6. 量化 GPT-2 测 PPL | `step6_gpt2_ppl.py` | `python step6_gpt2_ppl.py` | 是 |
| 7. 混合精度分解 | `step7_mixed_precision.py` | `python step7_mixed_precision.py` | 是 |
| 8/9. 源码阅读 | `step8_reading_guide.md` | 阅读 | — |

(在 `tutorial/` 目录下运行,或从仓库根目录 `python tutorial/xxx.py` 均可。)

## 学习主线

1. **第 2-3 步**:量化 = 把浮点区间映射到 256 个整数档位,误差来自 round。
   对称 (absmax) 简单但浪费档位,非对称 (zeropoint) 榨干档位。
2. **第 4 步(最关键)**:absmax 的步长由**最大的那一个数**决定。
   一个异常值 → 步长撑大 17 倍 → 其他 99.99% 的值误差爆炸。
3. **第 5 步**:异常值长在**列**(特征维度)上;矩阵乘只允许激活逐**行**
   量化 → 细粒度救不了 → 必须把异常列拆出来 → 混合精度分解的动机。
4. **第 6-7 步**:在真模型上验证。GPT-2 124M 太小,异常值尚未"涌现",
   所以分解收益不大 —— 这个"没效果"本身就是论文规模论点的证据。
5. **第 8-9 步**:带着自己的玩具实现去读工业代码,对照 Figure 2。

## 约定

- 全程用"模拟量化"(quantize → dequantize → 塞回 FP32),不写 Int8 内核,
  只研究精度,不研究速度/显存。
- 误差指标用平均绝对误差 (MAE);模型指标用固定文本上的困惑度 (PPL)。
