"""
GPT 模型架构
=============

一个最小的 decoder-only Transformer，遵循 GPT-2 架构，做了简化：
- LayerNorm → RMSNorm（更简单，效果相当）
- GeLU → ReLU（更简单的激活函数）
- 无偏置项

整个模型约 4000 个参数，1 层，4 个注意力头，16 维嵌入。
虽然很小，但包含了 GPT 的所有核心组件。

核心概念:
- Token Embedding: 将 token ID 映射为向量
- Position Embedding: 编码位置信息，让模型知道 token 的顺序
- Multi-Head Attention: 多个注意力头并行，捕捉不同类型的关系
- MLP: 每个位置独立的非线性变换，增加模型容量
- Residual Connection: 残差连接，帮助梯度流动
"""

import random

from microgpt.autograd import Value
from microgpt.data import vocab_size
from microgpt.nn import linear, softmax, rmsnorm

# 超参数
n_layer = 1
n_embd = 16
block_size = 16
n_head = 4
head_dim = n_embd // n_head

# 参数初始化：用小的高斯随机数初始化所有权重矩阵
matrix = lambda nout, nin, std=0.08: [
    [Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)
]
state_dict = {
    "wte": matrix(vocab_size, n_embd),  # [vocab_size, n_embd]
    "wpe": matrix(block_size, n_embd),  # [block_size, n_embd]
    "lm_head": matrix(vocab_size, n_embd),  # [vocab_size, n_embd]
}
for i in range(n_layer):
    state_dict[f"layer{i}.attn_wq"] = matrix(n_embd, n_embd)  # [n_embd, n_embd]
    state_dict[f"layer{i}.attn_wk"] = matrix(n_embd, n_embd)  # [n_embd, n_embd]
    state_dict[f"layer{i}.attn_wv"] = matrix(n_embd, n_embd)  # [n_embd, n_embd]
    state_dict[f"layer{i}.attn_wo"] = matrix(n_embd, n_embd)  # [n_embd, n_embd]
    state_dict[f"layer{i}.mlp_fc1"] = matrix(4 * n_embd, n_embd)  # [4*n_embd, n_embd]
    state_dict[f"layer{i}.mlp_fc2"] = matrix(n_embd, 4 * n_embd)  # [n_embd, 4*n_embd]

# 将所有参数展平为一维列表，方便优化器遍历
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")


def gpt(token_id, pos_id, keys, values):
    """GPT 前向传播：给定 token 和位置，输出下一个 token 的 logits"""
    tok_emb = state_dict["wte"][token_id]  # [n_embd]
    pos_emb = state_dict["wpe"][pos_id]  # [n_embd]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]  # [n_embd]
    x = rmsnorm(x)  # [n_embd] — 不多余，通过残差连接梯度会流回嵌入层
    print(x)

    for li in range(n_layer):
        # 1) Multi-head Attention
        x_residual = x  # [n_embd]
        x = rmsnorm(x)  # [n_embd]
        q = linear(x, state_dict[f"layer{li}.attn_wq"])  # [n_embd]
        k = linear(x, state_dict[f"layer{li}.attn_wk"])  # [n_embd]
        v = linear(x, state_dict[f"layer{li}.attn_wv"])  # [n_embd]
        keys[li].append(k)  # keys[li]: list of [n_embd], 长度 = seq_len
        values[li].append(v)  # values[li]: list of [n_embd], 长度 = seq_len
        x_attn = []  # 最终 [n_embd]，由 n_head 个 [head_dim] 拼接而成
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs : hs + head_dim]  # [head_dim]
            k_h = [ki[hs : hs + head_dim] for ki in keys[li]]  # seq_len 个 [head_dim]
            v_h = [vi[hs : hs + head_dim] for vi in values[li]]  # seq_len 个 [head_dim]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]  # [seq_len]
            attn_weights = softmax(attn_logits)  # [seq_len]，概率分布
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]  # [head_dim]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f"layer{li}.attn_wo"])  # [n_embd]
        x = [a + b for a, b in zip(x, x_residual)]  # [n_embd] 残差连接

        # 2) MLP
        x_residual = x  # [n_embd]
        x = rmsnorm(x)  # [n_embd]
        x = linear(x, state_dict[f"layer{li}.mlp_fc1"])  # [4*n_embd]
        x = [xi.relu() for xi in x]  # [4*n_embd]
        x = linear(x, state_dict[f"layer{li}.mlp_fc2"])  # [n_embd]
        x = [a + b for a, b in zip(x, x_residual)]  # [n_embd] 残差连接

    logits = linear(x, state_dict["lm_head"])  # [vocab_size]
    return logits
