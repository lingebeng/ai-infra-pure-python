# Tensor 类设计

## 背景

项目之前用嵌套 `list[list[float]]` 表示矩阵，缺少形状信息，操作零散。需要一个 Tensor 类作为基础设施，用一维数组 + shape + stride 存储数据，类似 PyTorch/numpy 的设计。

## 数据结构

```python
class Tensor:
    data: list[float]        # 一维扁平存储，多个 Tensor 可共享同一个 data
    shape: tuple[int, ...]   # 最多 3D，如 (2, 3, 4)
    stride: tuple[int, ...]  # 每个维度的步长，如 (12, 4, 1)
    offset: int              # data 中的起始偏移
```

**索引计算**：`t[i, j, k]` → `data[offset + i*stride[0] + j*stride[1] + k*stride[2]]`

**共享存储**：`transpose` 产生的新 Tensor 和原 Tensor 共享 data，只是 stride 不同。修改一个会影响另一个，与 PyTorch 行为一致。

## 创建方式

```python
# 从嵌套 list 创建（自动推导 shape）
t = Tensor([[1, 2, 3], [4, 5, 6]])  # shape=(2,3), stride=(3,1)

# 从一维数据 + shape 创建
t = Tensor([1,2,3,4,5,6], shape=(2,3))

# 工厂方法
Tensor.zeros(2, 3, 4)   # 全零
Tensor.ones(2, 3)        # 全一
Tensor.rand(2, 3)        # 随机 [0,1)
```

`__init__` 自动推断：传入嵌套 list 时递归展平并推导 shape；传入一维 list + shape 时直接使用。

## 操作

### 形状操作（零拷贝，共享 data）

- `t.transpose(axis0, axis1)` — 交换两个轴，只交换 shape 和 stride 对应维度
- `t.reshape(*new_shape)` — 连续时零拷贝（只改 shape/stride），非连续时先 `contiguous()`
- `t.is_contiguous()` — 判断 stride 是否为 row-major 紧凑排列
- `t.contiguous()` — 非连续时拷贝数据，返回新的连续 Tensor

### 矩阵乘法

- `t.matmul(other)` — 2D 矩阵乘法：`[M,K] @ [K,N] -> [M,N]`

### 逐元素运算（返回新 Tensor，新 data）

- `t + other` — Tensor + Tensor（形状相同）或 Tensor + 标量
- `t * other` — 同上
- `t - other`
- `-t`

第一版不做复杂的形状广播，只支持相同形状的 Tensor 之间，或 Tensor 与标量的运算。

### 信息与展示

- `t.shape` — 形状元组
- `t.stride` — 步长元组
- `t.ndim` — 维度数
- `t.numel()` — 元素总数
- `repr(t)` — 如 `Tensor(shape=(2,3), data=[[1,2,3],[4,5,6]])`

## 文件位置

`tensor.py`，项目根目录，与 `autograd.py` 同级。

## 与现有代码的关系

- **独立于 autograd.py**：Tensor 是纯数值操作，不带自动微分。以后可以做 AutogradTensor 来结合。
- **ops/ 后续改造**：Tensor 完成后，`ops/matrix.py` 和 `ops/attention/standard_attention.py` 基于 Tensor 重写。本次只做 Tensor 类本身。

## 维度限制

最多支持 3D（1D/2D/3D），覆盖当前 ops 的需求。

## 设计原则

1. **零依赖**：纯 Python，仅用 `random` 标准库
2. **stride 语义与 PyTorch 一致**：transpose 零拷贝，共享存储
3. **YAGNI**：第一版不做广播、不做 autograd、不做 N-D
