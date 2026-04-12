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
        # 1D: [N]
        n = logits.shape[0]
        max_val = max(logits[i] for i in range(n))
        exps = [math.exp(logits[i] - max_val) for i in range(n)]
        s = sum(exps)
        return Tensor([e / s for e in exps], shape=logits.shape)
    elif logits.ndim == 2:
        # 2D: [B, N]，对每一行做 softmax
        B, N = logits.shape
        result = []
        for b in range(B):
            max_val = max(logits[b, j] for j in range(N))
            exps = [math.exp(logits[b, j] - max_val) for j in range(N)]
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
    out = x.matmul(w.transpose(1, 0))
    if bias is not None:
        out = out + bias  # 广播: [B, out] + [out]
    return out
