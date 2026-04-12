from tensor import Tensor
import math


def relu(x: Tensor) -> Tensor:
    """ReLU 激活函数: max(0, x)，引入非线性"""
    return x.apply(lambda xi: max(0, xi))


def softmax(logits: Tensor) -> Tensor:
    """Softmax: 沿最后一个维度将 logits 转为概率分布
    logits: [*, N] -> [*, N]，最后一维的和为 1
    """
    if logits.ndim == 1:
        n = logits.shape[0]
        max_val = max(logits[i] for i in range(n))
        exps = [math.exp(logits[i] - max_val) for i in range(n)]
        s = sum(exps)
        return Tensor([e / s for e in exps], shape=logits.shape)
    elif logits.ndim == 2:
        B, N = logits.shape
        result = []
        for b in range(B):
            max_val = max(logits[b, j] for j in range(N))
            exps = [math.exp(logits[b, j] - max_val) for j in range(N)]
            s = sum(exps)
            result.extend([e / s for e in exps])
        return Tensor(result, shape=logits.shape)
    elif logits.ndim == 3:
        B, T, N = logits.shape
        result = []
        for b in range(B):
            for t in range(T):
                max_val = max(logits[b, t, j] for j in range(N))
                exps = [math.exp(logits[b, t, j] - max_val) for j in range(N)]
                s = sum(exps)
                result.extend([e / s for e in exps])
        return Tensor(result, shape=logits.shape)
    else:
        raise ValueError(f"softmax 暂不支持 {logits.ndim}D 张量")


def sigmoid(x: Tensor) -> Tensor:
    """Sigmoid 激活函数: 1 / (1 + exp(-x))，输出范围 (0, 1)"""
    return 1 / (1 + (-x).exp())


def silu(x: Tensor) -> Tensor:
    """SiLU 激活函数: x * sigmoid(x)，又称 swish，平滑版本的 ReLU"""
    return x * sigmoid(x)


def Linear(x: Tensor, w: Tensor, bias=None) -> Tensor:
    """线性层: y = x @ w.T + bias"""
    out = x.matmul(w.T)
    if bias is not None:
        out = out + bias  # 广播: [B, out] + [out]
    return out


def embedding(indices: Tensor, weight: Tensor) -> Tensor:
    """查表嵌入: 根据整数索引从 weight 中取行
    indices: Tensor，形状 [T] 或 [B, T]，元素为整数
    weight: [V, D] 词表嵌入矩阵
    返回: [T, D] 或 [B, T, D]
    """
    assert weight.ndim == 2, f"weight 需要 2D，got {weight.ndim}D"
    _, D = weight.shape

    if indices.ndim == 2:
        B, T = indices.shape
        result = [0.0] * (B * T * D)
        for b in range(B):
            for t in range(T):
                idx = int(indices[b, t])
                dst = (b * T + t) * D
                for d in range(D):
                    result[dst + d] = weight[idx, d]
        return Tensor(result, shape=(B, T, D))
    elif indices.ndim == 1:
        T = indices.shape[0]
        result = [0.0] * (T * D)
        for t in range(T):
            idx = int(indices[t])
            dst = t * D
            for d in range(D):
                result[dst + d] = weight[idx, d]
        return Tensor(result, shape=(T, D))
    else:
        raise ValueError(f"indices 需要 1D 或 2D，got {indices.ndim}D")


def rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm: x * weight / rms(x)
    x: [*, D]，weight: [D]
    对最后一维做归一化
    """
    D = x.shape[-1]
    assert weight.shape == (D,), f"weight 形状需要 ({D},)，got {weight.shape}"

    if x.ndim == 1:
        # [D]
        ms = sum(x[i] ** 2 for i in range(D)) / D
        rms = math.sqrt(ms + eps)
        result = [x[i] * weight[i] / rms for i in range(D)]
        return Tensor(result, shape=x.shape)

    elif x.ndim == 2:
        # [B, D]
        B = x.shape[0]
        result = [0.0] * (B * D)
        for b in range(B):
            ms = sum(x[b, d] ** 2 for d in range(D)) / D
            rms = math.sqrt(ms + eps)
            for d in range(D):
                result[b * D + d] = x[b, d] * weight[d] / rms
        return Tensor(result, shape=x.shape)

    elif x.ndim == 3:
        # [B, T, D]
        B, T = x.shape[0], x.shape[1]
        result = [0.0] * (B * T * D)
        for b in range(B):
            for t in range(T):
                ms = sum(x[b, t, d] ** 2 for d in range(D)) / D
                rms = math.sqrt(ms + eps)
                for d in range(D):
                    result[(b * T + t) * D + d] = x[b, t, d] * weight[d] / rms
        return Tensor(result, shape=x.shape)

    else:
        raise ValueError(f"rmsnorm 暂不支持 {x.ndim}D 张量")
