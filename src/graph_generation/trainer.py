# -*- coding: utf-8 -*-
"""
传播图生成训练器
"""

import numpy as np
import tensorflow.compat.v1 as tf
from scipy.sparse import coo_matrix

from .model import DVEAModel


class GraphTrainer:
    """传播图生成训练器"""

    def __init__(self, n_regions, seq_len=1, n_hiddens=16, n_embeddings=8):
        self.n_regions = n_regions
        self.seq_len = seq_len
        self.n_hiddens = n_hiddens
        self.n_embeddings = n_embeddings

        # 归一化邻接矩阵
        self.norm_adj = self._create_norm_adj()

        # 构建模型
        self.sess = tf.Session()
        self.model = DVEAModel(n_regions, seq_len, n_hiddens, n_embeddings)

    def _create_norm_adj(self):
        """创建归一化邻接矩阵"""
        # 基础邻接矩阵（地区间的基础连接，如地理邻接）
        adj = np.eye(self.n_regions)
        adj_coo = coo_matrix(adj)

        # 归一化
        rows = np.array(adj.sum(1)).flatten()
        d_inv_sqrt = np.power(rows, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)

        normalized = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        normalized = coo_matrix(normalized)

        edges = np.vstack((normalized.row, normalized.col)).transpose()
        values = normalized.data

        return (edges, values)

    def train(self, epidemic_data, epochs=100, lr=0.001):
        """
        训练传播图生成模型

        参数:
            epidemic_data: np.ndarray [T, n_regions] 疫情时序数据
            epochs: 训练轮数
            lr: 学习率
        """
        self.model.train(self.sess, epidemic_data, self.norm_adj, epochs, lr)

    def generate_propagation_matrices(self, epidemic_data):
        """
        生成动态传播矩阵

        返回:
            propagation_matrices: list of np.ndarray [n_regions, n_regions]
        """
        return self.model.generate(self.sess, epidemic_data, self.norm_adj)

    def save_propagation_matrices(self, matrices, save_path):
        """保存传播矩阵"""
        np.save(save_path, np.array(matrices))
        print(f"传播矩阵已保存: {save_path}")
