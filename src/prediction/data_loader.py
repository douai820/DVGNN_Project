# -*- coding: utf-8 -*-
"""
疫情数据加载器
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class EpidemicDataset(Dataset):
    """
    疫情时空预测数据集

    负责：
    1. 加载疫情时序数据
    2. 滑动窗口采样
    3. 数据归一化
    """

    def __init__(self, data_path, propagation_path=None,
                 seq_len=30, pre_len=6,
                 train_ratio=0.8, week_window=1, day_window=1, recent_window=1):
        """
        参数:
            data_path: 疫情数据路径 (.npz)
            propagation_path: 传播矩阵路径 (.npy)
            seq_len: 输入序列长度
            pre_len: 预测长度
            train_ratio: 训练集比例
        """
        self.seq_len = seq_len
        self.pre_len = pre_len

        # 加载数据
        data = np.load(data_path)['data']  # [T, N, F]
        self.n_regions = data.shape[1]

        if propagation_path:
            self.propagation = np.load(propagation_path)  # [T, N, N]
        else:
            self.propagation = None

        # 滑动窗口采样
        self.samples = self._create_samples(data)

        # 划分训练/测试
        n_train = int(len(self.samples) * train_ratio)
        self.train_samples = self.samples[:n_train]
        self.test_samples = self.samples[n_train:]

    def _create_samples(self, data):
        """滑动窗口采样"""
        samples = []
        for i in range(len(data) - self.seq_len - self.pre_len + 1):
            x = data[i:i+self.seq_len]
            y = data[i+self.seq_len:i+self.seq_len+self.pre_len]
            samples.append((x, y))
        return samples

    def __len__(self):
        return len(self.train_samples)

    def get_test(self):
        return self.test_samples

    def get_data_info(self):
        """返回数据信息"""
        return {
            'n_regions': self.n_regions,
            'seq_len': self.seq_len,
            'pre_len': self.pre_len,
            'train_size': len(self.train_samples),
            'test_size': len(self.test_samples)
        }
