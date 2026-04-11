"""
推理生成
========

训练好模型后，用自回归方式生成新文本：
1. 从 BOS token 开始
2. 模型预测下一个 token 的概率分布
3. 按概率采样一个 token
4. 重复直到生成 BOS（结束）或达到最大长度

核心概念:
- 自回归生成: 每一步的输出成为下一步的输入
- 温度: 控制生成的"创意程度"，低温更保守，高温更随机
- 采样: 按概率分布随机选择，而非总是选最大概率
"""

import random

from microgpt.data import uchars, BOS, vocab_size
from microgpt.model import gpt, n_layer, block_size
from microgpt.nn import softmax


def generate(num_samples=20, temperature=0.5):
    """生成 num_samples 个新名字"""
    print("\n--- inference (new, hallucinated names) ---")
    for sample_idx in range(num_samples):
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        token_id = BOS
        sample = []
        for pos_id in range(block_size):
            logits = gpt(token_id, pos_id, keys, values)  # [vocab_size]
            probs = softmax([l / temperature for l in logits])  # [vocab_size]
            token_id = random.choices(
                range(vocab_size), weights=[p.data for p in probs]
            )[0]
            if token_id == BOS:
                break
            sample.append(uchars[token_id])
        print(f"sample {sample_idx+1:2d}: {''.join(sample)}")


if __name__ == "__main__":
    generate()
