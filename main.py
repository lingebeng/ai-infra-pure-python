"""
MicroGPT — 纯 Python 实现的 GPT 训练与推理
=============================================

基于 Karpathy 的 microgpt.py，拆分为模块化结构。
运行此文件即可完成完整的训练和生成流程。

原文: "The most atomic way to train and run inference for a GPT
in pure, dependency-free Python. This file is the complete algorithm.
Everything else is just efficiency." — @karpathy
"""

from microgpt.train import train
from microgpt.generate import generate

if __name__ == "__main__":
    train()
    generate()
