# -*- coding: utf-8 -*-
"""
Todolist 第 2、3 步:absmax 量化 与 zeropoint 量化(对应论文 2.1 节)。

直接运行本文件即可完成两步的"完成标准"自检:
    python tutorial/quant.py

====================== 背景知识 ======================
Int8 只有 256 个档位。量化的本质是:把连续的浮点数区间,映射到这 256 个
整数档位上;反量化则是把整数档位映射回浮点数。信息损失来自 round()。

两种映射方式:
  absmax(对称量化):
      X_i8 = round(127 * X / max(|X|))
    以 0 为中心,把 [-absmax, +absmax] 线性映射到 [-127, 127]。
    优点:反量化只需除一个 scale,矩阵乘里最好处理。
    缺点:若数据分布不对称(比如 ReLU 输出全为非负),负半轴的
    128 个档位完全空置,精度白白损失一半。

  zeropoint(非对称量化):
      scale = 255 / (max(X) - min(X))          # 动态范围 → 255 个档位
      zp    = round(-scale * min(X)) - 128     # 把 min(X) 平移到 -128
      X_i8  = round(scale * X + zp)
    把 [min, max] 整段映射到 [-128, 127],不浪费任何档位。
    代价:反量化多一个减法,矩阵乘内核里要额外处理零点交叉项。
"""
import torch


# ---------------------------------------------------------------------------
# 第 2 步:absmax 量化 / 反量化
# ---------------------------------------------------------------------------
def absmax_quantize(x: torch.Tensor):
    """对称量化:返回 (int8 张量, 缩放常数 scale)。

    scale 的含义:1 个浮点单位对应多少个 int8 档位。
    量化步长(相邻两个档位间的浮点间隔)= 1/scale = absmax/127。
    步长越大,round() 引入的误差越大 —— 这是后面异常值实验的关键。
    """
    scale = 127.0 / x.abs().max()
    x_q = (x * scale).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale


def absmax_dequantize(x_q: torch.Tensor, scale) -> torch.Tensor:
    return x_q.to(torch.float32) / scale


# ---------------------------------------------------------------------------
# 第 3 步:zeropoint 量化 / 反量化
# ---------------------------------------------------------------------------
def zeropoint_quantize(x: torch.Tensor):
    """非对称量化:返回 (int8 张量, scale, zeropoint)。"""
    x_min, x_max = x.min(), x.max()
    scale = 255.0 / (x_max - x_min)
    zeropoint = (-scale * x_min).round() - 128
    x_q = (x * scale + zeropoint).round().clamp(-128, 127).to(torch.int8)
    return x_q, scale, zeropoint


def zeropoint_dequantize(x_q: torch.Tensor, scale, zeropoint) -> torch.Tensor:
    return (x_q.to(torch.float32) - zeropoint) / scale


# ---------------------------------------------------------------------------
# 误差度量:平均绝对误差(MAE),以及相对于张量平均幅度的百分比
# ---------------------------------------------------------------------------
def mae(x: torch.Tensor, x_dq: torch.Tensor) -> float:
    return (x - x_dq).abs().mean().item()


def relative_mae(x: torch.Tensor, x_dq: torch.Tensor) -> float:
    return mae(x, x_dq) / x.abs().mean().item()


# ---------------------------------------------------------------------------
# 自检:对应两步的"完成标准"
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)

    # --- 第 2 步完成标准:随机正态张量,量化→反量化,误差在 1% 量级 ---
    x = torch.randn(10000)
    x_q, s = absmax_quantize(x)
    x_dq = absmax_dequantize(x_q, s)
    print("=== 第 2 步:absmax 自检(标准正态张量)===")
    print(f"  absmax = {x.abs().max():.3f}, 量化步长 = {1/s:.5f}")
    print(f"  MAE = {mae(x, x_dq):.5f}  (相对平均幅度 {relative_mae(x, x_dq):.2%})")
    # 理论期望:round 的误差均匀分布在 ±半个步长内,MAE ≈ 步长/4
    print(f"  理论 MAE ≈ 步长/4 = {1/s/4:.5f}\n")

    # --- 第 3 步完成标准:ReLU 输出(全非负),zeropoint 误差应明显小于 absmax ---
    x_relu = torch.relu(torch.randn(10000))  # 一半是 0,一半是正数
    xq_a, s_a = absmax_quantize(x_relu)
    err_absmax = mae(x_relu, absmax_dequantize(xq_a, s_a))
    xq_z, s_z, zp = zeropoint_quantize(x_relu)
    err_zp = mae(x_relu, zeropoint_dequantize(xq_z, s_z, zp))

    print("=== 第 3 步:非对称分布上 absmax vs zeropoint ===")
    print(f"  absmax    MAE = {err_absmax:.5f}   <- [-127, 0) 的档位全部空置")
    print(f"  zeropoint MAE = {err_zp:.5f}   <- 255 个档位全部用于 [0, max]")
    print(f"  误差比 absmax/zeropoint = {err_absmax/err_zp:.2f}x (理论约 2x)")
    assert err_zp < err_absmax, "zeropoint 应当明显优于 absmax!"
    print("  ✓ 亲眼确认:absmax 在非对称分布上浪费了一半量化范围")
