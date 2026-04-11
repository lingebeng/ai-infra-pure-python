import sys

sys.path.insert(0, ".")
from tensor import Tensor

# 测试从嵌套 list 创建
t = Tensor([[1, 2, 3], [4, 5, 6]])
assert t.shape == (2, 3), f"shape 错误: {t.shape}"
assert t.stride == (3, 1), f"stride 错误: {t.stride}"
assert t.ndim == 2
assert t.numel() == 6

# 测试索引
assert t[0, 0] == 1
assert t[0, 2] == 3
assert t[1, 0] == 4
assert t[1, 2] == 6

# 测试负索引
assert t[-1, -1] == 6
assert t[-1, 0] == 4

# 测试赋值
t[0, 0] = 99
assert t[0, 0] == 99

# 测试从一维 + shape 创建
t2 = Tensor([1, 2, 3, 4, 5, 6], shape=(2, 3))
assert t2.shape == (2, 3)
assert t2[1, 1] == 5

# 测试 3D
t3 = Tensor([[[1, 2], [3, 4], [5, 6]], [[7, 8], [9, 10], [11, 12]]])
assert t3.shape == (2, 3, 2)
assert t3.stride == (6, 2, 1)
assert t3[0, 0, 0] == 1
assert t3[1, 2, 1] == 12

# 测试 1D
t1 = Tensor([10, 20, 30])
assert t1.shape == (3,)
assert t1.stride == (1,)
assert t1[0] == 10
assert t1[2] == 30

print("Task 1: 全部通过")

# === Task 2: 工厂方法与 repr ===

# zeros
z = Tensor.zeros(2, 3)
assert z.shape == (2, 3)
assert z[0, 0] == 0.0
assert z[1, 2] == 0.0

# ones
o = Tensor.ones(3)
assert o.shape == (3,)
assert o[0] == 1.0
assert o[2] == 1.0

# rand
r = Tensor.rand(2, 3)
assert r.shape == (2, 3)
assert all(0.0 <= r[i, j] < 1.0 for i in range(2) for j in range(3))

# tolist
t = Tensor([[1, 2], [3, 4]])
assert t.tolist() == [[1, 2], [3, 4]]

# repr
assert "shape=(2, 2)" in repr(t)

# 3D tolist
t3 = Tensor.zeros(2, 3, 4)
lst = t3.tolist()
assert len(lst) == 2
assert len(lst[0]) == 3
assert len(lst[0][0]) == 4

print("Task 2: 全部通过")

# === Task 3: transpose 与 contiguous ===

# 2D transpose
t = Tensor([[1, 2, 3], [4, 5, 6]])  # shape=(2,3)
tt = t.transpose(0, 1)  # shape=(3,2)
assert tt.shape == (3, 2)
assert tt.stride == (1, 3)  # stride 互换
assert tt[0, 0] == 1
assert tt[0, 1] == 4
assert tt[2, 0] == 3
assert tt[2, 1] == 6

# 共享存储验证：修改 tt 影响 t
tt[0, 0] = 99
assert t[0, 0] == 99
t[0, 0] = 1  # 恢复

# is_contiguous
assert t.is_contiguous()
assert not tt.is_contiguous()

# contiguous 拷贝
ttc = tt.contiguous()
assert ttc.is_contiguous()
assert ttc.shape == (3, 2)
assert ttc[0, 0] == 1
assert ttc[2, 1] == 6
# 修改拷贝不影响原始
ttc[0, 0] = 999
assert tt[0, 0] == 1

# 3D transpose
t3 = Tensor([[[1, 2], [3, 4], [5, 6]], [[7, 8], [9, 10], [11, 12]]])  # (2,3,2)
t3t = t3.transpose(0, 2)  # (2,3,2) -> (2,3,2) 但 stride 变了
assert t3t.shape == (2, 3, 2)
assert t3t[0, 0, 0] == 1
assert t3t[1, 0, 0] == 2  # 原来的 t3[0,0,1]
assert t3t[0, 2, 1] == 11  # 原来的 t3[1,2,0]

# swap axes (1,2) on 3D
t3s = t3.transpose(1, 2)  # (2,3,2) -> (2,2,3)
assert t3s.shape == (2, 2, 3)
assert t3s[0, 0, 0] == 1
assert t3s[0, 0, 1] == 3
assert t3s[0, 0, 2] == 5

print("Task 3: 全部通过")

# === Task 4: reshape ===

# 2D -> 1D
t = Tensor([[1, 2, 3], [4, 5, 6]])
t_flat = t.reshape(6)
assert t_flat.shape == (6,)
assert t_flat[0] == 1
assert t_flat[5] == 6

# 1D -> 2D
t_2d = t_flat.reshape(3, 2)
assert t_2d.shape == (3, 2)
assert t_2d[0, 0] == 1
assert t_2d[2, 1] == 6

# 2D -> 3D
t_3d = t.reshape(2, 1, 3)
assert t_3d.shape == (2, 1, 3)
assert t_3d[0, 0, 2] == 3
assert t_3d[1, 0, 0] == 4

# 连续 reshape 共享存储
t_flat2 = t.reshape(6)
assert t_flat2._data is t._data

# 非连续 tensor 的 reshape（先 contiguous）
tt = t.transpose(0, 1)  # (3,2), non-contiguous
tt_flat = tt.reshape(6)
assert tt_flat.shape == (6,)
assert tt_flat[0] == 1
assert tt_flat[1] == 4  # transpose 后第一行是 [1, 4]

# 元素数不匹配应报错
try:
    t.reshape(5)
    assert False, "应该报错"
except AssertionError as e:
    assert "不匹配" in str(e)

print("Task 4: 全部通过")

# === Task 5: 逐元素运算 ===

a = Tensor([[1, 2], [3, 4]])
b = Tensor([[10, 20], [30, 40]])

c = a + b
assert c[0, 0] == 11
assert c[1, 1] == 44

c = a + 10
assert c[0, 0] == 11
assert c[1, 1] == 14

c = 10 + a
assert c[0, 0] == 11

c = a * b
assert c[0, 0] == 10
assert c[1, 1] == 160

c = a * 3
assert c[0, 0] == 3
assert c[1, 0] == 9

c = 3 * a
assert c[0, 0] == 3

c = b - a
assert c[0, 0] == 9
assert c[1, 1] == 36

c = 10 - a
assert c[0, 0] == 9
assert c[1, 1] == 6

c = -a
assert c[0, 0] == -1
assert c[1, 1] == -4

# 非连续 tensor 的运算
at = a.transpose(0, 1)
bt = b.transpose(0, 1)
ct = at + bt
assert ct.shape == (2, 2)
assert ct[0, 0] == 11
assert ct[0, 1] == 33

# 返回新 tensor 不影响原始
c = a + b
assert a[0, 0] == 1

print("Task 5: 全部通过")

# === Task 6: matmul ===

a = Tensor([[1, 2, 3], [4, 5, 6]])  # [2, 3]
b = Tensor([[7, 8], [9, 10], [11, 12]])  # [3, 2]
c = a.matmul(b)  # [2, 2]
assert c.shape == (2, 2)
assert c[0, 0] == 58
assert c[0, 1] == 64
assert c[1, 0] == 139
assert c[1, 1] == 154

# 单位矩阵
eye = Tensor([[1, 0], [0, 1]])
x = Tensor([[3, 4], [5, 6]])
y = x.matmul(eye)
assert y[0, 0] == 3
assert y[1, 1] == 6

# 非连续 tensor 的 matmul
at = a.transpose(0, 1)  # [3, 2]
c2 = at.matmul(a)  # [3, 2] @ [2, 3] -> [3, 3]
assert c2.shape == (3, 3)
assert c2[0, 0] == 17
assert c2[0, 1] == 22
assert c2[0, 2] == 27

# 维度不匹配应报错
try:
    a.matmul(a)
    assert False, "应该报错"
except AssertionError as e:
    assert "不匹配" in str(e)

print("Task 6: 全部通过")
print("\n=== 所有测试通过 ===")
