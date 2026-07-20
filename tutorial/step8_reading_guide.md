# 第 8、9 步:源码对照阅读导读

前面 7 步你已经徒手实现了一遍,现在带着"我写过玩具版"的底气去读工业实现。

## 第 8 步:bitsandbytes 的 LLM.int8()

```bash
git clone https://github.com/TimDettmers/bitsandbytes
```

只需要读两个文件(以 0.41~0.43 版本为参考,行号可能漂移,按符号名搜索):

### 入口:`bitsandbytes/nn/modules.py` → `Linear8bitLt`

- `__init__(..., threshold=0.0, ...)`:注意默认阈值是 **0.0(不分解)**!
  我们熟悉的 6.0 是**调用方**传进来的 —— 去 transformers 里搜
  `BitsAndBytesConfig` 的 `llm_int8_threshold=6.0`,这才是论文阈值的落点。
- `forward()`:核心只有一行 —— 调 `bnb.matmul(x, self.weight, state=self.state)`,
  真正的逻辑全在 autograd 函数里。

### 核心:`bitsandbytes/autograd/_functions.py` → `MatMul8bitLt.forward`

对照你的 `step7_mixed_precision.py` 和论文 Figure 2,逐行找对应:

| 你的玩具版 | bitsandbytes | 论文 Figure 2 |
|---|---|---|
| `col_absmax > threshold` 找异常列 | `F.double_quant(A, threshold=...)` 返回的 `coo_tensorA`(异常元素坐标) | 黄色异常列的选取 |
| `x[..., outlier]` 取出 FP16 子矩阵 | `state.idx` + `extract_outliers` 得到 `subA`/`subB` | 分解出的 FP16 小矩阵乘 |
| `quant_dequant_rowwise(x)` | `CA, SCA`(int8 数据 + 逐行 scale) | 蓝色部分逐行量化 |
| `quant_dequant_colwise(w)` | `CB, SCB`(逐列 scale) | 蓝色部分逐列量化 |
| 模拟:round 后除回 scale | 真内核:`igemmlt` int8 矩阵乘 + `mm_dequant` 反量化 | Int8 GEMM |
| `y_hi + y_int8` 相加 | `output += torch.matmul(subA, state.subB)` | 两路结果求和 |

带着三个问题读,读完自问自答:
1. 它怎么检测异常列?(答案在 `double_quant` 的 threshold 分支,
   返回稀疏 COO 坐标,而不是像我们一样用 bool 掩码)
2. 权重的异常行是什么时候取出的?(第一次 forward 时缓存进 `state.subB`,
   因为异常列的位置在推理时基本稳定 —— 论文 3.2 节的"systematic"观察)
3. 为什么它把权重量化放在 `Linear8bitLt` 第一次 forward 而不是加载时?

## 第 9 步(可选):AWQ 的另一种哲学

```bash
git clone https://github.com/mit-han-lab/llm-awq
```

只对比一个问题:**同样面对"少数通道很重要",两家的处理哲学**。

- LLM.int8():**分离**。异常列拆出来走 FP16 旁路,代码体现为
  *运行时的两路 matmul + 求和*(你在 `MatMul8bitLt` 里看到的结构)。
- AWQ:**保护**。重要通道不拆走,而是量化前乘一个 per-channel 缩放 s
  把它们"放大",让量化网格对它们更精细;s 的倒数被吸收进上一层权重,
  推理时**没有任何额外分支**。代码体现为 *离线搜索脚本*:
  看 `awq/quantize/auto_scale.py`(搜索每层最优 s)和
  `pre_quant.py` 里用少量校准数据统计激活幅度 —— 注意它同样是
  **看激活值来决定哪些权重通道重要**,和 LLM.int8() 的观察一脉相承。

一句话总结:LLM.int8() 把复杂度留在**推理时**(动态分解),
AWQ 把复杂度留在**量化时**(离线搜索),推理侧一身轻松 ——
这也是后来 AWQ 在部署侧更流行的原因之一。
