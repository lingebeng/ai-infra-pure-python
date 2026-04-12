# nn 模块设计

## 背景

基于 Tensor 实现的神经网络基础操作。所有函数都是纯函数式的：接收 Tensor，返回新 Tensor，不持有状态。权重管理由调用方负责。

## 文件位置

`nn.py`，项目根目录

## 依赖

仅依赖 `tensor.py` 的 Tensor 类和 Python 标准库 `math`。

## 操作

### 线性层

- `Linear(x, w, bias=None)` — `y = x @ w.T + bias`
  - `x`: `[B, in_features]`
  - `w`: `[out_features, in_features]`
  - `bias`: `[out_features]`，可选，通过广播自动对齐到 `[B, out_features]`

### 激活函数

- `relu(x)` — `max(0, x)`，引入非线性
- `sigmoid(x)` — `1 / (1 + exp(-x))`，输出范围 (0, 1)
- `silu(x)` — `x * sigmoid(x)`，又称 swish，平滑版 ReLU
- `softmax(logits)` — 沿最后一维转为概率分布，支持 1D/2D/3D

### Embedding

- `embedding(indices, weight)` — 查表嵌入
  - `indices`: `Tensor`，形状 `[T]` 或 `[B, T]`，元素为整数
  - `weight`: `[V, D]` 词表嵌入矩阵
  - 返回: `[T, D]` 或 `[B, T, D]`
  - 通过 `tolist()` + `int()` 取整数索引，从 weight 中取对应行

### RMSNorm

- `rmsnorm(x, weight, eps=1e-6)` — RMS 归一化
  - `x`: `[*, D]`，`weight`: `[D]`
  - 公式: `x_i * w_i / rms(x)`，其中 `rms(x) = sqrt(mean(x^2) + eps)`
  - 支持 1D/2D/3D
  - 与 LLaMA 的归一化方式一致，比 LayerNorm 更简单（无 bias、不减均值）

### softmax 实现细节

- 减去最大值再取 exp，防止数值溢出
- 1D/2D/3D: 对最后一维独立做

## 设计决策

1. **函数式而非 OOP**：没有 `nn.Module` 基类，每个操作就是一个函数。简单直接，足够当前需求。
2. **无状态**：函数不持有权重，权重作为参数传入。后续加 autograd 时再考虑是否需要 Module 抽象。
3. **依赖广播**：Linear 的 bias 加法依赖 Tensor 的广播能力，不手动展开。

## 当前限制

- softmax、rmsnorm 只支持最多 3D
- 没有 Dropout、BatchNorm 等训练辅助操作
- 没有损失函数（CrossEntropy 等）
