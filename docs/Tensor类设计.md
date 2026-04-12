# Tensor 类设计

## 背景

项目之前用嵌套 `list[list[float]]` 表示矩阵，缺少形状信息，操作零散。需要一个 Tensor 类作为基础设施，用一维数组 + shape + stride 存储数据，类似 PyTorch/numpy 的设计。

## 数据结构

```python
class Tensor:
    _data: list              # 一维扁平存储，支持 int 和 float，多个 Tensor 可共享同一个 data
    _shape: tuple[int, ...]   # 最多 3D，如 (2, 3, 4)
    _stride: tuple[int, ...]  # 每个维度的步长，如 (12, 4, 1)
    _offset: int              # data 中的起始偏移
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

### 逐元素运算（支持广播）

- `t + other`、`t - other`、`t * other`、`t / other`、`-t`
- 支持 Tensor 与 Tensor 或 Tensor 与标量
- Tensor 间运算遵循 NumPy 广播规则（见下文）
- `t.exp()` — 逐元素 e^x
- `t.log()` — 逐元素 ln(x)
- `t.apply(func)` — 对每个元素应用任意函数

### 广播规则

1. 维度数不同时，左侧补 1 对齐
2. 逐维比较：相等则保留，有一个为 1 则扩展，否则报错

```
(2, 3) + (3,)     → (2, 3)      # bias 加法
(3, 1) + (1, 4)   → (3, 4)      # 两边都扩展
(2, 1, 3) + (4, 3) → (2, 4, 3)  # 高维广播
```

实现方式：遍历输出 shape 的每个位置，用 `idx % dim_size` 对 size=1 的维度取模（始终为 0），实现逻辑上的重复而不实际复制数据。

### 归约操作

- `t.sum()` — 全局求和，返回标量 Tensor
- `t.sum(axis=n)` — 沿指定轴求和，去掉该维度

### 矩阵乘法（支持 batch 广播）

- `t.matmul(other)` — 最后两维做矩阵乘法
  - 2D: `[M,K] @ [K,N] → [M,N]`
  - 3D+: batch 维度按广播规则对齐
  - `[B,M,K] @ [K,N] → [B,M,N]`（自动广播）
  - `[B,M,K] @ [B,K,N] → [B,M,N]`

### 信息与展示

- `t.shape` — 形状元组
- `t.stride` — 步长元组
- `t.ndim` — 维度数
- `t.numel()` — 元素总数
- `t.tolist()` — 转为嵌套 list（支持 0D~3D）
- `repr(t)` — 如 `Tensor(shape=(2,3), data=[[1,2,3],[4,5,6]])`

## 文件位置

- `tensor.py` — Tensor 类，项目根目录

## 设计原则

1. **零依赖**：纯 Python，仅用 `math`、`random` 标准库
2. **stride 语义与 PyTorch 一致**：transpose 零拷贝，共享存储
3. **NumPy 兼容广播**：逐元素运算和 matmul 都支持广播
4. **渐进式构建**：先有 Tensor，再有 nn，后续加 autograd

## 当前限制

- `tolist()` 和 `contiguous()` 硬编码了 1D/2D/3D，不支持 4D+
- 广播和 matmul 的索引逻辑本身支持任意维度，但受限于上述方法
