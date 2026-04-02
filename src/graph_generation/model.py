# -*- coding: utf-8 -*-
"""
DVEAModel: 动态疫情传播图自编码器

从疫情时序数据中学习地区间的动态传播关系
"""

import tensorflow.compat.v1 as tf
import numpy as np
import math

tf.disable_v2_behavior()


class DVEAModel:
    """
    动态变分疫情传播自编码器

    核心功能：
    1. 使用GCN编码疫情数据得到隐变量
    2. 通过隐变量外积重构传播矩阵
    3. 学习地区间的动态传播关系
    """

    def __init__(self, n_regions, seq_len, n_hiddens=16, n_embeddings=8):
        """
        参数:
            n_regions: 地区数量
            seq_len: 输入序列长度
            n_hiddens: GCN隐藏层维度
            n_embeddings: 潜变量维度
        """
        self.n_regions = n_regions
        self.seq_len = seq_len
        self.n_hiddens = n_hiddens
        self.n_embeddings = n_embeddings

        self._build_model()

    def _build_model(self):
        """构建模型图"""
        # 输入
        self.input1 = tf.placeholder(tf.float32, [self.n_regions, self.seq_len])
        self.input2 = tf.placeholder(tf.float32, [self.n_regions, self.seq_len])
        self.norm_adj = tf.sparse_placeholder(tf.float32, [self.n_regions, self.n_regions])

        # 编码器权重
        W0 = self._uniform_weights([self.seq_len, self.n_hiddens], 'W0')
        mu_B0 = tf.Variable(tf.constant(0.01, dtype=tf.float32, shape=[self.n_hiddens]))
        mu_W1 = self._uniform_weights([self.n_hiddens, self.n_embeddings], 'mu_W1')
        mu_B1 = tf.Variable(tf.constant(0.01, dtype=tf.float32, shape=[self.n_embeddings]))

        sigma_B0 = tf.Variable(tf.constant(0.01, dtype=tf.float32, shape=[self.n_hiddens]))
        sigma_W1 = self._uniform_weights([self.n_hiddens, self.n_embeddings], 'sigma_W1')
        sigma_B1 = tf.Variable(tf.constant(0.01, dtype=tf.float32, shape=[self.n_embeddings]))

        # 编码
        h1 = tf.nn.relu(tf.sparse_tensor_dense_matmul(self.norm_adj, tf.matmul(self.input1, W0)) + mu_B0)
        h2 = tf.nn.relu(tf.sparse_tensor_dense_matmul(self.norm_adj, tf.matmul(self.input2, W0)) + sigma_B0)

        self.mu = tf.nn.sigmoid(tf.sparse_tensor_dense_matmul(self.norm_adj, tf.matmul(h1, mu_W1)) + mu_B1)
        log_sigma = tf.nn.sigmoid(tf.sparse_tensor_dense_matmul(self.norm_adj, tf.matmul(h2, sigma_W1)) + sigma_B1)
        self.sigma = tf.exp(log_sigma)

        # 解码器
        self.Weight_fi = self._uniform_weights([self.n_regions, self.n_regions], 'Weight_fi')
        Sigma_Embedding = tf.matmul(self.mu, tf.transpose(self.sigma))
        Sigma_Weight_fi = 2 * tf.matmul(self.Weight_fi, tf.transpose(self.Weight_fi))

        # 高斯负对数似然
        diff = Sigma_Embedding - Sigma_Weight_fi
        index = -1 * tf.abs(
            tf.log(Sigma_Embedding + 1e-4)
            - tf.log(2 * math.pi * tf.abs(tf.square(Sigma_Embedding) - Sigma_Weight_fi) + 1e-4)
            + tf.divide(tf.square(Sigma_Embedding), tf.square(Sigma_Embedding) - Sigma_Weight_fi + 1e-4)
        )
        self.propagation_pred = tf.exp(index)

        # 损失函数
        self._build_loss()

    def _uniform_weights(self, shape, name):
        """均匀分布初始化"""
        limit = np.sqrt(6.0 / (shape[0] + shape[1]))
        return tf.Variable(tf.random_uniform(shape, -limit, limit, dtype=tf.float32), name=name)

    def _build_loss(self):
        """构建损失函数"""
        # KL散度
        self.latent_loss = -(
            0.5 / self.n_regions
        ) * tf.reduce_mean(
            tf.reduce_sum(1 + 2 * tf.log(self.sigma + 1e-8) - tf.square(self.mu) - tf.square(self.sigma), 1)
        )

        # 重构损失
        adj_dense = tf.sparse_tensor_to_dense(self.norm_adj, validate_indices=False)
        w1 = (self.n_regions * self.n_regions - tf.reduce_sum(adj_dense)) / (tf.reduce_sum(adj_dense) + 1e-8)
        self.recon_loss = w1 * tf.reduce_mean(
            tf.nn.weighted_cross_entropy_with_logits(targets=adj_dense, logits=self.propagation_pred, pos_weight=w1)
        )

        self.total_loss = self.latent_loss + self.recon_loss

    def train(self, sess, train_data, norm_adj_data, epochs=100, lr=0.001):
        """
        训练模型

        参数:
            sess: tf.Session
            train_data: np.ndarray [T, n_regions] 疫情时序数据
            norm_adj_data: 归一化邻接矩阵
            epochs: 训练轮数
            lr: 学习率
        """
        optimizer = tf.train.GradientDescentOptimizer(lr).minimize(self.total_loss)
        sess.run(tf.global_variables_initializer())

        for epoch in range(epochs):
            for t in range(train_data.shape[0] - self.seq_len):
                input1 = train_data[t:t+self.seq_len].T
                input2 = train_data[t+1:t+1+self.seq_len].T

                feed = {self.input1: input1, self.input2: input2, self.norm_adj: norm_adj_data}
                _, loss, lat, recon = sess.run([optimizer, self.total_loss, self.latent_loss, self.recon_loss], feed)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: Loss={loss:.4f}, KL={lat:.4f}, Recon={recon:.4f}")

    def generate(self, sess, data, norm_adj_data):
        """
        生成传播矩阵

        返回:
            propagation_matrices: list of np.ndarray
        """
        matrices = []
        for t in range(data.shape[0] - self.seq_len):
            input1 = data[t:t+self.seq_len].T
            input2 = data[t+1:t+1+self.seq_len].T

            feed = {self.input1: input1, self.input2: input2, self.norm_adj: norm_adj_data}
            adj = sess.run(self.propagation_pred, feed)
            matrices.append(adj)

        return matrices
