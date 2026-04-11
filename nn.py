"""
神经网络基础操作
================

这些是构建 Transformer 所需的基本数学操作，独立于具体模型架构。
它们操作的是 Value 对象的列表（即向量），所有运算都会被 autograd 追踪。

核心概念:
- linear: 矩阵乘法，神经网络最基本的操作，y = Wx
- softmax: 将任意实数向量转为概率分布（和为 1）
- rmsnorm: 归一化层，稳定训练过程（比 LayerNorm 更简单）
"""


def linear(x, w):
    """线性变换: y = Wx，其中 w 是权重矩阵，x 是输入向量
    x: [in_dim], w: [out_dim, in_dim] -> 返回 [out_dim]
    """
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]


def softmax(logits):
    """将 logits 转为概率分布，减去最大值防止数值溢出
    logits: [n] -> 返回 [n]，概率之和为 1
    """
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rmsnorm(x):
    """RMS 归一化: 用均方根缩放向量，使其尺度稳定
    x: [n] -> 返回 [n]
    """
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]
