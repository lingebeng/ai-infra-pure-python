"""
Tensor
======

基于一维数组 + shape + stride 的张量实现。
stride 记录每个维度移动一步需要跳过的元素数，
使得 transpose 等操作可以零拷贝（只改 stride，共享底层数据）。

核心概念:
- data: 一维 list[float]，扁平存储所有元素
- shape: 张量的形状，如 (2, 3, 4)
- stride: 每个维度的步长，如 (12, 4, 1)
- offset: data 中的起始偏移，支持 view/slice
- 索引计算: t[i,j,k] = data[offset + i*stride[0] + j*stride[1] + k*stride[2]]
"""

import math


def _broadcast_shapes(shape_a, shape_b):
    """按 NumPy 规则计算广播后的形状：从右对齐，每个维度要么相等要么为 1"""
    ndim = max(len(shape_a), len(shape_b))
    # 左侧补 1 对齐
    a = (1,) * (ndim - len(shape_a)) + tuple(shape_a)
    b = (1,) * (ndim - len(shape_b)) + tuple(shape_b)
    result = []
    for da, db in zip(a, b):
        if da == db:
            result.append(da)
        elif da == 1:
            result.append(db)
        elif db == 1:
            result.append(da)
        else:
            raise ValueError(f"形状无法广播: {shape_a} vs {shape_b}")
    return tuple(result)


def _compute_strides(shape):
    """计算 row-major 紧凑排列的 stride"""
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _flatten(data) -> tuple[list[float], tuple[int, ...]]:
    """递归展平嵌套 list，返回 (flat_list, shape)"""
    if not isinstance(data, (list, tuple)):
        return [data], ()
    if len(data) == 0:
        return [], (0,)
    first_flat, inner_shape = _flatten(data[0])
    flat = list(first_flat)
    for item in data[1:]:
        item_flat, item_shape = _flatten(item)
        assert item_shape == inner_shape, f"形状不一致: {item_shape} vs {inner_shape}"
        flat.extend(item_flat)
    return flat, (len(data),) + inner_shape


class Tensor:
    _data: list  # list[int] 或 list[float]
    _shape: tuple[int, ...]
    _stride: tuple[int, ...]
    _offset: int

    def __init__(self, data, shape=None, stride=None, offset=0):
        if isinstance(data, Tensor):
            self._data = data._data
            self._shape = data._shape
            self._stride = data._stride
            self._offset = data._offset
            return

        if shape is not None:
            self._data = list(data)
            self._shape = tuple(shape)
        else:
            self._data, self._shape = _flatten(data)

        if stride is not None:
            self._stride = tuple(stride)
        else:
            self._stride = _compute_strides(self._shape)

        self._offset = offset

    @property
    def shape(self):
        return self._shape

    @property
    def stride(self):
        return self._stride

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def T(self):
        """转置。交换最后两个轴，1D 不变"""
        if self.ndim >= 2:
            return self.transpose(-2, -1)
        return self

    def numel(self):
        result = 1
        for s in self._shape:
            result *= s
        return result

    def _index(self, indices):
        """将多维索引映射到 data 中的一维位置"""
        if not isinstance(indices, tuple):
            indices = (indices,)
        assert len(indices) == len(
            self._shape
        ), f"索引维度 {len(indices)} != 张量维度 {len(self._shape)}"
        pos = self._offset
        for idx, s, st in zip(indices, self._shape, self._stride):
            if idx < 0:
                idx += s
            assert 0 <= idx < s, f"索引 {idx} 超出维度大小 {s}"
            pos += idx * st
        return pos

    def __getitem__(self, indices):
        return self._data[self._index(indices)]

    def __setitem__(self, indices, value):
        self._data[self._index(indices)] = value

    @staticmethod
    def zeros(*shape):
        """创建全零张量"""
        n = 1
        for s in shape:
            n *= s
        return Tensor([0.0] * n, shape=shape)

    @staticmethod
    def ones(*shape):
        """创建全一张量"""
        n = 1
        for s in shape:
            n *= s
        return Tensor([1.0] * n, shape=shape)

    @staticmethod
    def rand(*shape):
        """创建随机张量，元素在 [0, 1)"""
        import random

        n = 1
        for s in shape:
            n *= s
        return Tensor([random.random() for _ in range(n)], shape=shape)

    def tolist(self) -> list | float:
        """将 Tensor 转为嵌套 list"""
        if self.ndim == 0:
            return self._data[self._offset]
        if self.ndim == 1:
            return [self[i] for i in range(self._shape[0])]
        if self.ndim == 2:
            return [
                [self[i, j] for j in range(self._shape[1])]
                for i in range(self._shape[0])
            ]
        if self.ndim == 3:
            return [
                [
                    [self[i, j, k] for k in range(self._shape[2])]
                    for j in range(self._shape[1])
                ]
                for i in range(self._shape[0])
            ]
        raise ValueError(f"tolist 不支持 {self.ndim}D 张量")

    def __repr__(self):
        return f"Tensor(shape={self._shape}, data={self.tolist()})"

    def is_contiguous(self):
        """判断 stride 是否为 row-major 紧凑排列"""
        expected = _compute_strides(self._shape)
        return self._stride == expected

    def contiguous(self):
        """返回连续存储的 Tensor。已连续则返回自身，否则拷贝数据"""
        if self.is_contiguous():
            return self
        new_data = [0.0] * self.numel()
        new_stride = _compute_strides(self._shape)
        if self.ndim == 1:
            for i in range(self._shape[0]):
                new_data[i] = self[i]
        elif self.ndim == 2:
            for i in range(self._shape[0]):
                for j in range(self._shape[1]):
                    new_data[i * new_stride[0] + j] = self[i, j]
        elif self.ndim == 3:
            for i in range(self._shape[0]):
                for j in range(self._shape[1]):
                    for k in range(self._shape[2]):
                        new_data[i * new_stride[0] + j * new_stride[1] + k] = self[
                            i, j, k
                        ]
        return Tensor(new_data, shape=self._shape)

    def transpose(self, axis0, axis1):
        """交换两个轴，零拷贝（共享底层 data）"""
        if axis0 < 0:
            axis0 += self.ndim
        if axis1 < 0:
            axis1 += self.ndim
        assert (
            0 <= axis0 < self.ndim and 0 <= axis1 < self.ndim
        ), f"轴 {axis0}, {axis1} 超出维度 {self.ndim}"
        new_shape = list(self._shape)
        new_stride = list(self._stride)
        new_shape[axis0], new_shape[axis1] = new_shape[axis1], new_shape[axis0]
        new_stride[axis0], new_stride[axis1] = new_stride[axis1], new_stride[axis0]
        t = Tensor.__new__(Tensor)
        t._data = self._data  # 共享底层数据！
        t._shape = tuple(new_shape)
        t._stride = tuple(new_stride)
        t._offset = self._offset
        return t

    def reshape(self, *new_shape):
        """改变形状。连续时零拷贝，非连续时先 contiguous()"""
        new_numel = 1
        for s in new_shape:
            new_numel *= s
        assert (
            new_numel == self.numel()
        ), f"reshape 元素数不匹配: {self.numel()} vs {new_numel}"
        src = self.contiguous()
        t = Tensor.__new__(Tensor)
        t._data = src._data
        t._shape = tuple(new_shape)
        t._stride = _compute_strides(new_shape)
        t._offset = src._offset
        return t

    def _elementwise(self, other, op):
        """逐元素运算的通用实现，支持广播"""
        if not isinstance(other, Tensor):
            # 标量快速路径
            a = self.contiguous()
            result_data = [
                op(a._data[a._offset + i], other) for i in range(self.numel())
            ]
            return Tensor(result_data, shape=self._shape)

        # 计算广播后的形状
        out_shape = _broadcast_shapes(self._shape, other._shape)

        # 形状相同时走快速路径
        if self._shape == other._shape:
            a = self.contiguous()
            b = other.contiguous()
            result_data = [
                op(a._data[a._offset + i], b._data[b._offset + i])
                for i in range(self.numel())
            ]
            return Tensor(result_data, shape=self._shape)

        # 广播路径：用多维索引迭代
        a = self.contiguous()
        b = other.contiguous()
        ndim = len(out_shape)
        # 左侧补 1 对齐
        a_shape = (1,) * (ndim - a.ndim) + a._shape
        b_shape = (1,) * (ndim - b.ndim) + b._shape
        # 用原始 stride，左侧补 0（新增的 size=1 维度不移动）
        a_strides = (0,) * (ndim - a.ndim) + _compute_strides(a._shape)
        b_strides = (0,) * (ndim - b.ndim) + _compute_strides(b._shape)

        out_numel = 1
        for s in out_shape:
            out_numel *= s
        out_strides = _compute_strides(out_shape)

        result_data = [0.0] * out_numel
        for flat_idx in range(out_numel):
            # 从 flat index 还原多维索引
            remainder = flat_idx
            a_pos = a._offset
            b_pos = b._offset
            for d in range(ndim):
                idx = remainder // out_strides[d] if d < ndim - 1 else remainder
                remainder = remainder % out_strides[d] if d < ndim - 1 else 0
                # 广播维度取模：size=1 的维度 idx 始终为 0
                a_idx = idx % a_shape[d]
                b_idx = idx % b_shape[d]
                a_pos += a_idx * a_strides[d]
                b_pos += b_idx * b_strides[d]
            result_data[flat_idx] = op(a._data[a_pos], b._data[b_pos])

        return Tensor(result_data, shape=out_shape)

    def __add__(self, other):
        return self._elementwise(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._elementwise(other, lambda a, b: a + b)

    def __mul__(self, other):
        return self._elementwise(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._elementwise(other, lambda a, b: a * b)

    def __sub__(self, other):
        return self._elementwise(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._elementwise(other, lambda a, b: b - a)

    def __neg__(self):
        return self._elementwise(-1, lambda a, b: a * b)

    def __truediv__(self, other):
        return self._elementwise(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._elementwise(other, lambda a, b: b / a)

    def exp(self):
        """逐元素 exp"""
        return self.apply(lambda x: math.exp(x))

    def log(self):
        """逐元素 log"""
        return self.apply(lambda x: math.log(x))

    def sum(self, axis=None):
        """求和。axis=None 全局求和，axis=int 沿指定轴求和"""
        a = self.contiguous()
        if axis is None:
            total = 0.0
            for i in range(self.numel()):
                total += a._data[a._offset + i]
            return Tensor([total], shape=())

        if axis < 0:
            axis += self.ndim
        assert 0 <= axis < self.ndim, f"轴 {axis} 超出维度 {self.ndim}"

        new_shape = self._shape[:axis] + self._shape[axis + 1 :]
        if not new_shape:
            new_shape = ()
        new_numel = 1
        for s in new_shape:
            new_numel *= s
        result_data = [0.0] * new_numel

        # 用多维索引迭代原张量
        src_strides = _compute_strides(self._shape)
        dst_strides = _compute_strides(new_shape) if new_shape else ()
        for flat_idx in range(self.numel()):
            # 还原多维索引
            remainder = flat_idx
            indices = []
            for d in range(self.ndim):
                if d < self.ndim - 1:
                    indices.append(remainder // src_strides[d])
                    remainder = remainder % src_strides[d]
                else:
                    indices.append(remainder)

            # 去掉 axis 维度得到目标索引
            dst_indices = indices[:axis] + indices[axis + 1 :]
            dst_pos = 0
            for i, st in zip(dst_indices, dst_strides):
                dst_pos += i * st
            result_data[dst_pos] += a._data[a._offset + flat_idx]

        return Tensor(result_data, shape=new_shape)

    def matmul(self, other):
        """矩阵乘法，支持 batch 广播
        2D: [M,K] @ [K,N] -> [M,N]
        3D+: batch 维度按广播规则对齐，最后两维做矩阵乘
        """
        assert self.ndim >= 2 and other.ndim >= 2, (
            f"matmul 需要至少 2D 张量，got {self.ndim}D 和 {other.ndim}D"
        )
        M, K = self._shape[-2], self._shape[-1]
        K2, N = other._shape[-2], other._shape[-1]
        assert K == K2, f"维度不匹配: ...{self._shape[-2:]}) @ ...{other._shape[-2:]})"

        # 2D 快速路径
        if self.ndim == 2 and other.ndim == 2:
            result_data = [0.0] * (M * N)
            for i in range(M):
                for j in range(N):
                    s = 0.0
                    for k in range(K):
                        s += self[i, k] * other[k, j]
                    result_data[i * N + j] = s
            return Tensor(result_data, shape=(M, N))

        # batch 路径：广播 batch 维度
        a_batch = self._shape[:-2]
        b_batch = other._shape[:-2]
        batch_shape = _broadcast_shapes(a_batch, b_batch) if (a_batch or b_batch) else ()

        batch_numel = 1
        for s in batch_shape:
            batch_numel *= s

        out_shape = batch_shape + (M, N)
        result_data = [0.0] * (batch_numel * M * N)
        batch_strides = _compute_strides(batch_shape) if batch_shape else ()

        # 对齐 batch 维度
        ndim_b = len(batch_shape)
        a_batch_shape = (1,) * (ndim_b - len(a_batch)) + a_batch
        b_batch_shape = (1,) * (ndim_b - len(b_batch)) + b_batch
        a_batch_strides = ((0,) * (ndim_b - len(a_batch)) + _compute_strides(self._shape)[:-2]) if ndim_b else ()
        b_batch_strides = ((0,) * (ndim_b - len(b_batch)) + _compute_strides(other._shape)[:-2]) if ndim_b else ()
        a_mat_stride = (K, 1)  # [M, K] 的 stride
        b_mat_stride = (N, 1)  # [K, N] 的 stride

        a = self.contiguous()
        b = other.contiguous()

        for batch_idx in range(batch_numel):
            # 还原 batch 多维索引 -> 计算 a, b 的 batch offset
            remainder = batch_idx
            a_off = a._offset
            b_off = b._offset
            for d in range(ndim_b):
                idx = remainder // batch_strides[d] if d < ndim_b - 1 else remainder
                remainder = remainder % batch_strides[d] if d < ndim_b - 1 else 0
                a_off += (idx % a_batch_shape[d]) * a_batch_strides[d]
                b_off += (idx % b_batch_shape[d]) * b_batch_strides[d]

            # 做这个 batch 的 [M,K] @ [K,N]
            out_off = batch_idx * M * N
            for i in range(M):
                for j in range(N):
                    s = 0.0
                    for k in range(K):
                        s += a._data[a_off + i * a_mat_stride[0] + k * a_mat_stride[1]] \
                           * b._data[b_off + k * b_mat_stride[0] + j * b_mat_stride[1]]
                    result_data[out_off + i * N + j] = s

        return Tensor(result_data, shape=out_shape)

    def __matmul__(self, other):
        return self.matmul(other)

    def apply(self, func):
        """对每个元素应用函数，返回新 Tensor"""
        a = self.contiguous()
        result_data = [func(a._data[a._offset + i]) for i in range(self.numel())]
        return Tensor(result_data, shape=self._shape)
