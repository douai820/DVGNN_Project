# -*- coding: utf-8 -*-
"""
传播图生成入口

从疫情时序数据中学习地区间的动态传播关系
"""

import os
import numpy as np

from src.graph_generation.trainer import GraphTrainer


def main():
    print("=" * 50)
    print("DVEAE 传播图生成")
    print("=" * 50)

    # 数据路径
    data_path = 'data/epidemic/epidemic_data.npz'

    # 检查数据
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在: {data_path}")
        print("请准备疫情数据，格式: [T时刻 × N地区 × F特征]")
        return

    # 加载数据
    print(f"\n加载数据: {data_path}")
    data = np.load(data_path)['data']
    print(f"数据形状: {data.shape} (T时刻 × N地区 × F特征)")

    n_regions = data.shape[1]

    # 初始化训练器
    print("\n初始化模型...")
    trainer = GraphTrainer(
        n_regions=n_regions,
        seq_len=1,
        n_hiddens=16,
        n_embeddings=8
    )

    # 训练
    print("\n开始训练...")
    trainer.train(data, epochs=100, lr=0.001)

    # 生成传播矩阵
    print("\n生成传播矩阵...")
    matrices = trainer.generate_propagation_matrices(data)
    print(f"生成 {len(matrices)} 个传播矩阵")

    # 保存
    save_path = 'results/propagation/dynamic_propagation.npy'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    trainer.save_propagation_matrices(matrices, save_path)

    print("\n完成!")


if __name__ == '__main__':
    main()
