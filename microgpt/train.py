"""
训练循环
========

用 Adam 优化器训练 GPT 模型。训练过程：
1. 取一个文档，转为 token 序列
2. 逐 token 前向传播，计算交叉熵损失
3. 反向传播计算梯度
4. Adam 更新参数

核心概念:
- 交叉熵损失: -log(正确 token 的概率)，越低说明模型预测越准
- Adam 优化器: 自适应学习率，比 SGD 更稳定
- 学习率衰减: 训练后期减小学习率，帮助收敛
"""

import random

from microgpt.data import docs, tokenize
from microgpt.model import params, gpt, n_layer, block_size
from microgpt.nn import softmax


def train(num_steps=1000):
    """训练模型 num_steps 步"""
    # Adam 优化器参数
    learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
    m = [0.0] * len(params)
    v = [0.0] * len(params)

    for step in range(num_steps):
        # 取一个文档并分词
        doc = docs[step % len(docs)]
        tokens = tokenize(doc)  # [seq_len+2]，包含首尾 BOS
        n = min(block_size, len(tokens) - 1)

        # 前向传播：逐 token 计算，构建计算图
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values)  # [vocab_size]
            probs = softmax(logits)  # [vocab_size]
            loss_t = -probs[target_id].log()  # 标量 Value
            losses.append(loss_t)
        loss = (1 / n) * sum(losses)  # 标量 Value — May yours be low.

        # 反向传播
        loss.backward()

        # Adam 参数更新
        lr_t = learning_rate * (1 - step / num_steps)
        for i, p in enumerate(params):
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad**2
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v[i] / (1 - beta2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat**0.5 + eps_adam)
            p.grad = 0

        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end="\r")
