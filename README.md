# ai-infra-pure-python

受 Andrej Karpathy 的 [microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) 启发，从零实现 AI 基础设施。

**零依赖**，不用 NumPy、PyTorch，仅用 Python 标准库（`math`、`random`），从底层实现张量运算和神经网络模块。

## 项目结构

```
tensor.py          # Tensor 类：stride-based 张量
nn.py              # 神经网络模块：Linear、激活函数、Embedding、RMSNorm
docs/
  Tensor类设计.md   # Tensor 设计文档
  nn模块设计.md     # nn 模块设计文档
```

## 快速开始

```python
from tensor import Tensor
from nn import Linear, softmax, embedding, rmsnorm, silu

# 创建张量
x = Tensor([[1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]])       # [2, 3]

# 广播运算
bias = Tensor([0.1, 0.2, 0.3])      # [3]
print(x + bias)                      # [2, 3] + [3] 自动广播

# 矩阵乘法
w = Tensor([[1, 0, 1],
            [0, 1, 1]])              # [2, 3]
print(x @ w.T)                       # [2, 3] @ [3, 2] -> [2, 2]

# Embedding 查表
vocab = Tensor.rand(100, 16)         # 词表 [100, 16]
ids = Tensor([3, 7, 42])
print(embedding(ids, vocab).shape)   # (3, 16)

# RMSNorm
normed = rmsnorm(x, Tensor([1.0, 1.0, 1.0]))

# Linear + 激活
w2 = Tensor.rand(4, 3)
out = silu(Linear(x, w2))            # [2, 3] -> [2, 4]
```

## 已实现的功能

### Tensor (`tensor.py`)

| 类别 | 操作                                             |
| ---- | ------------------------------------------------ |
| 创建 | `Tensor(data)`, `zeros`, `ones`, `rand`          |
| 形状 | `reshape`, `transpose`, `.T`, `contiguous`       |
| 运算 | `+`, `-`, `*`, `/`, `@`, `-t` (支持广播)         |
| 数学 | `exp`, `log`, `apply(func)`                      |
| 归约 | `sum()`, `sum(axis=n)`                           |
| 信息 | `shape`, `stride`, `ndim`, `numel()`, `tolist()` |

**核心设计**：一维 `list` 存储 + `shape`/`stride`/`offset`，`transpose` 零拷贝共享底层数据。广播遵循 NumPy 规则，`matmul` 支持 batch 维度广播。

### nn (`nn.py`)

| 操作      | 函数                     | 说明                        |
| --------- | ------------------------ | --------------------------- |
| 线性层    | `Linear(x, w, bias)`     | `x @ w.T + bias`，bias 可选 |
| ReLU      | `relu(x)`                | `max(0, x)`                 |
| Sigmoid   | `sigmoid(x)`             | `1 / (1 + exp(-x))`         |
| SiLU      | `silu(x)`                | `x * sigmoid(x)`            |
| Softmax   | `softmax(x)`             | 沿最后一维概率化            |
| Embedding | `embedding(ids, weight)` | 整数索引查表                |
| RMSNorm   | `rmsnorm(x, weight)`     | LLaMA 风格归一化            |

**设计风格**：纯函数式，无状态，权重作为参数传入。

## 路线图

- [x] Tensor（stride-based 存储、广播、batch matmul）
- [x] nn（Linear、激活函数、Embedding、RMSNorm）
- [ ] Autograd（计算图 + 反向传播）
- [ ] 搭建 Transformer 模型（前向推理）
- [ ] 训练循环（损失函数 + 优化器）

## 设计原则

1. **零依赖** — 纯 Python 标准库，理解每一行底层逻辑
2. **PyTorch 语义** — stride 共享存储、NumPy 广播规则、`@` 运算符
3. **渐进式构建** — Tensor → nn → autograd → model
