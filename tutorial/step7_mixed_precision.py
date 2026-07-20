# -*- coding: utf-8 -*-
"""
Todolist 第 7 步(进阶):简化版 LLM.int8() 混合精度分解。

运行:python tutorial/step7_mixed_precision.py
完成标准:相比"全部 int8"的 W8A8 量化,PPL 劣化收窄。
同时记录:GPT-2 124M 的异常维度很弱(论文 Table 4:只有 1-2 个),
所以差距可能不大 —— 这本身就是对"异常值随规模涌现"的一次验证。

与第 6 步的区别:第 6 步只量化**权重**;本步在每个线性层的 forward 里
同时模拟量化**激活值 X**和权重 W(W8A8),更接近论文 Table 1 的设定,
激活值里的异常维度才会真正兴风作浪。

分解逻辑(论文 Figure 2 / 公式 4):
    找出 |X| > 阈值 的特征维度(列)—— 异常列
    Y = X[:, 异常列] @ W[异常列, :]     <- 保持高精度(占比 ~0.1%)
      + Q(X[:, 正常列]) @ Q(W[正常列, :])  <- int8(占比 ~99.9%)
"""
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from gpt2_utils import load_gpt2, perplexity

torch.manual_seed(0)


def quant_dequant_rowwise(x):
    """激活值:逐行(每个 token 一个 scale)absmax 模拟量化。
    形状 [..., K],沿最后一维取 absmax。clamp 防止全零行除零。"""
    scale = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    return (x * scale).round().clamp(-127, 127) / scale


def quant_dequant_colwise(w):
    """权重:逐列(每个输出通道一个 scale)absmax 模拟量化。形状 [K, N]。"""
    scale = 127.0 / w.abs().amax(dim=0, keepdim=True).clamp(min=1e-8)
    return (w * scale).round().clamp(-127, 127) / scale


class MixedPrecisionConv1D(nn.Module):
    """包住一个 Conv1D,在 forward 里做模拟 W8A8 + 混合精度分解。

    threshold=inf  -> 没有列会被判为异常,退化成"全部 int8"(对照组)
    threshold=6.0  -> 论文默认阈值,异常列走高精度旁路
    """

    # 类变量:统计整个模型里检测到的异常列(层名 -> 维度编号集合)
    outlier_log = {}

    def __init__(self, conv: Conv1D, threshold: float, name: str = ""):
        super().__init__()
        self.weight = conv.weight        # [in_features, out_features]
        self.bias = conv.bias
        self.threshold = threshold
        self.name = name
        # 权重是静态的,提前量化好正常部分没意义(异常列由输入决定),
        # 教学从简:每次 forward 现算。真实内核里权重只量化一次。

    def forward(self, x):
        # x: [batch, seq, in_features]。每个特征维度取整个 batch 的最大幅度
        col_absmax = x.abs().amax(dim=(0, 1))            # [in_features]
        outlier = col_absmax > self.threshold            # bool 掩码

        if outlier.any():
            ids = outlier.nonzero().flatten().tolist()
            self.outlier_log.setdefault(self.name, set()).update(ids)

        w = self.weight
        # 高精度旁路:异常列的激活 x 对应权重的**行**(内积维度对齐)
        y = x[..., outlier] @ w[outlier, :] if outlier.any() else 0.0
        # int8 通路:激活逐行量化、权重逐列量化(第 5 步讲过为什么只能这样)
        y = y + quant_dequant_rowwise(x[..., ~outlier]) @ quant_dequant_colwise(w[~outlier, :])
        return y + self.bias


def wrap_all_linears(model, threshold):
    """把 12 个 block 里的 4 个 Conv1D 全部换成混合精度版本。"""
    for i, block in enumerate(model.transformer.h):
        block.attn.c_attn = MixedPrecisionConv1D(block.attn.c_attn, threshold, f"h.{i}.attn.c_attn")
        block.attn.c_proj = MixedPrecisionConv1D(block.attn.c_proj, threshold, f"h.{i}.attn.c_proj")
        block.mlp.c_fc    = MixedPrecisionConv1D(block.mlp.c_fc,    threshold, f"h.{i}.mlp.c_fc")
        block.mlp.c_proj  = MixedPrecisionConv1D(block.mlp.c_proj,  threshold, f"h.{i}.mlp.c_proj")


if __name__ == "__main__":
    results = []
    for name, threshold in [
        ("FP32 基线",                    None),
        ("W8A8 全量化 (threshold=inf)",  float("inf")),
        ("W8A8 + 分解 (threshold=6.0)",  6.0),
    ]:
        # 每轮重新加载干净模型,避免包装层叠加
        model, tokenizer = load_gpt2()
        MixedPrecisionConv1D.outlier_log = {}
        if threshold is not None:
            wrap_all_linears(model, threshold)
        ppl = perplexity(model, tokenizer)
        n_outlier_layers = len(MixedPrecisionConv1D.outlier_log)
        all_dims = set().union(*MixedPrecisionConv1D.outlier_log.values()) \
            if MixedPrecisionConv1D.outlier_log else set()
        results.append((name, ppl, len(all_dims)))
        print(f"{name:<32} PPL = {ppl:8.3f}   "
              f"异常维度数 = {len(all_dims)}(出现在 {n_outlier_layers} 个层)")
        del model

    base, full, mixed = (r[1] for r in results)
    print(f"""
=== 结论 ===
· 全量化相对基线的 PPL 劣化:  +{full - base:.3f}
· 分解后相对基线的 PPL 劣化:  +{mixed - base:.3f}
· 检测到的异常维度只有 {results[2][2]} 个左右(768 维中),验证了论文 Table 4:
  GPT-2 这个量级只有 1-2 个弱异常维度,异常值现象尚未"涌现"。
  如果换成 6.7B 以上的模型,全量化会直接崩溃,而分解几乎无损 ——
  同样的代码,不同的规模,天壤之别。把这个数字记进你的实验笔记。
""")
