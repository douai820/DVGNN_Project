# -*- coding: utf-8 -*-
"""
预测训练器
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .model import DVEPCNModel


class PredictionTrainer:
    """疫情预测训练器"""

    def __init__(self, n_regions, c_in=1, c_out=32, seq_len=30, pre_len=6, K=3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_regions = n_regions

        # 基础邻接矩阵
        adj = np.eye(n_regions)
        self.adj = torch.FloatTensor(adj).to(self.device)

        # 创建模型
        self.model = DVEPCNModel(c_in, c_out, n_regions, seq_len, pre_len, K).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def train(self, train_X, train_Y, epochs=50, batch_size=16):
        """
        训练模型

        参数:
            train_X: np.ndarray [N, C, regions, seq_len]
            train_Y: np.ndarray [N, regions, pre_len]
            epochs: 训练轮数
            batch_size: 批大小
        """
        train_X_t = torch.FloatTensor(train_X).to(self.device)
        train_Y_t = torch.FloatTensor(train_Y).to(self.device)

        loader = DataLoader(TensorDataset(train_X_t, train_Y_t), batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            self.model.train()
            losses = []

            for bx, by in loader:
                self.optimizer.zero_grad()
                pred = self.model(bx, self.adj)
                loss = self.criterion(pred, by)
                loss.backward()
                self.optimizer.step()
                losses.append(loss.item())

            if (epoch + 1) % 10 == 0:
                avg_loss = np.mean(losses)
                print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}")

    def evaluate(self, test_X, test_Y):
        """
        评估模型

        返回:
            mae, rmse, mape
        """
        self.model.eval()
        test_X_t = torch.FloatTensor(test_X).to(self.device)
        test_Y_t = torch.FloatTensor(test_Y).to(self.device)

        with torch.no_grad():
            pred = self.model(test_X_t, self.adj)

            # MAE
            mae = torch.mean(torch.abs(pred - test_Y_t)).item()

            # RMSE
            rmse = torch.sqrt(torch.mean((pred - test_Y_t) ** 2)).item()

            # MAPE
            mape = torch.mean(torch.abs((pred - test_Y_t) / (test_Y_t + 1e-8))) * 100

        return mae, rmse, mape

    def predict(self, x):
        """预测"""
        self.model.eval()
        x_t = torch.FloatTensor(x).to(self.device)
        with torch.no_grad():
            return self.model(x_t, self.adj).cpu().numpy()

    def save_model(self, path):
        """保存模型"""
        torch.save(self.model.state_dict(), path)
        print(f"模型已保存: {path}")

    def load_model(self, path):
        """加载模型"""
        self.model.load_state_dict(torch.load(path))
        print(f"模型已加载: {path}")
