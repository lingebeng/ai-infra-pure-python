"""
数据集与分词器
==============

GPT 需要把文本转成数字才能处理。这个模块负责：
1. 加载训练数据（一个名字列表）
2. 构建字符级词表（每个字符 → 一个整数 ID）
3. 提供 tokenize() 函数将文本转为 token 序列

核心概念:
- 字符级分词: 最简单的分词方式，每个字符就是一个 token
- BOS token: Beginning of Sequence，标记序列的开始和结束
- vocab_size: 词表大小，决定了模型嵌入层的维度
"""

import os
import random

random.seed(42)

# 加载数据集：约 32000 个英文名字
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# 构建字符级词表
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")


def tokenize(doc):
    """将文档转为 token 序列：[BOS] + [字符ID...] + [BOS]"""
    return [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
