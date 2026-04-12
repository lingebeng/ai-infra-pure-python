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
    _data: list[float]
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
        """逐元素运算的通用实现"""
        a = self.contiguous()
        if isinstance(other, Tensor):
            assert (
                self._shape == other._shape
            ), f"形状不匹配: {self._shape} vs {other._shape}"
            b = other.contiguous()
            result_data = [
                op(a._data[a._offset + i], b._data[b._offset + i])
                for i in range(self.numel())
            ]
        else:
            result_data = [
                op(a._data[a._offset + i], other) for i in range(self.numel())
            ]
        return Tensor(result_data, shape=self._shape)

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
        if isinstance(other, Tensor):
            return self._elementwise(other, lambda a, b: a / b)
        return self._elementwise(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._elementwise(other, lambda a, b: b / a)

    def exp(self):
        """逐元素 exp"""
        return self.apply(lambda x: math.exp(x))

    def matmul(self, other):
        """2D 矩阵乘法: [M, K] @ [K, N] -> [M, N]"""
        assert (
            self.ndim == 2 and other.ndim == 2
        ), f"matmul 需要 2D 张量，got {self.ndim}D 和 {other.ndim}D"
        M, K = self._shape
        K2, N = other._shape
        assert K == K2, f"维度不匹配: [{M},{K}] @ [{K2},{N}]"
        result_data = [0.0] * (M * N)
        for i in range(M):
            for j in range(N):
                s = 0.0
                for k in range(K):
                    s += self[i, k] * other[k, j]
                result_data[i * N + j] = s
        return Tensor(result_data, shape=(M, N))

    def apply(self, func):
        """对每个元素应用函数，返回新 Tensor"""
        a = self.contiguous()
        result_data = [func(a._data[a._offset + i]) for i in range(self.numel())]
        return Tensor(result_data, shape=self._shape)
