# -*- coding: utf-8 -*-
"""
疫情预测训练入口

利用动态传播矩阵进行时空预测
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


# ================================================================
# 模型定义
# ================================================================
class SpatioTemporalBlock(nn.Module):
    """时空图卷积块"""
    def __init__(self, c_in, c_out, num_nodes, K=3):
        super().__init__()
        self.gc = nn.Conv2d(c_in * K, c_out, 1)
        self.tc = nn.Conv2d(c_in, c_in * 2, (3, 1), padding=(1, 0))
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.PReLU()
        self.A_hat = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.01)

    def forward(self, x, adj):
        B, C, N, T = x.shape
        K = 3

        # 图卷积
        adj = adj + torch.eye(N, device=adj.device) + self.A_hat
        d = torch.sum(adj, dim=1)
        D_inv_sqrt = torch.diag(torch.pow(d + 1e-10, -0.5))
        L = torch.eye(N, device=adj.device) - D_inv_sqrt @ adj @ D_inv_sqrt

        T0 = torch.eye(N, device=adj.device).unsqueeze(0)
        T1 = L.unsqueeze(0)
        T2 = 2 * (L @ L) + T1

        A_stack = T0 + T1 + T2
        x_gc = torch.einsum('bnm,bmct->bnct', A_stack, x)
        x_gc = x_gc.reshape(B, N, -1, T).permute(0, 2, 1, 3)
        x_gc = self.gc(x_gc)

        # 时间卷积
        x_tc = x.permute(0, 2, 1, 3)
        x_tc = self.tc(x_tc).permute(0, 2, 1, 3)

        x_out = x_gc + x_tc[:, :self.gc.out_channels, :, :]
        x_out = self.bn(x_out)
        x_out = self.act(x_out)

        return x_out


class DVEPCN(nn.Module):
    """动态疫情传播卷积网络"""
    def __init__(self, c_in, c_out, num_nodes, seq_len, pre_len):
        super().__init__()
        self.block1 = SpatioTemporalBlock(c_in, 64, num_nodes, K=3)
        self.block2 = SpatioTemporalBlock(64, 64, num_nodes, K=3)
        self.conv_out = nn.Conv2d(64, c_out, (1, pre_len))
        self.fc = nn.Linear(seq_len, pre_len)

    def forward(self, x, adj):
        x = x.unsqueeze(1)
        x = self.block1(x, adj)
        x = self.block2(x, adj)
        x = self.conv_out(x).squeeze(-1)
        return x


# ================================================================
# 数据处理
# ================================================================
def load_data(data_path, adj_path):
    """加载时序数据和邻接矩阵"""
    features = pd.read_csv(data_path).values
    adj = pd.read_csv(adj_path, header=None).values
    return features, adj


def scaled_laplacian(adj):
    """计算缩放拉普拉斯矩阵"""
    n = adj.shape[0]
    d = np.sum(adj, axis=1)
    D = np.diag(d)
    L = D - adj
    with np.errstate(divide='ignore'):
        inv_D = np.diag(1.0 / np.sqrt(d))
    L_norm = inv_D @ L @ inv_D
    L_norm = np.nan_to_num(L_norm, nan=0.0)
    return L_norm


def create_sequences(features, seq_len=30, pre_len=6, train_rate=0.8):
    """创建滑动窗口数据"""
    T, N = features.shape
    X, Y = [], []
    for i in range(T - seq_len - pre_len + 1):
        X.append(features[i:i+seq_len])
        Y.append(features[i+seq_len:i+seq_len+pre_len])

    X, Y = np.array(X), np.array(Y)
    X = X.transpose(0, 2, 1)
    Y = Y.transpose(0, 2, 1)

    n_train = int(len(X) * train_rate)
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


# ================================================================
# 训练
# ================================================================
def train_model(model, train_X, train_Y, test_X, test_Y, adj_tensor, epochs=50, batch_size=16, lr=0.001):
    """训练模型"""
    train_X_t = torch.FloatTensor(train_X).to(DEVICE)
    train_Y_t = torch.FloatTensor(train_Y).to(DEVICE)
    test_X_t = torch.FloatTensor(test_X).to(DEVICE)
    test_Y_t = torch.FloatTensor(test_Y).to(DEVICE)
    adj_t = adj_tensor.to(DEVICE)

    loader = DataLoader(TensorDataset(train_X_t, train_Y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion = nn.MSELoss()

    history = {"loss": [], "mae": [], "rmse": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx, adj_t)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            test_pred = model(test_X_t, adj_t)
            test_mae = mean_absolute_error(test_Y_t.cpu().numpy().flatten(), test_pred.cpu().numpy().flatten())
            test_rmse = np.sqrt(mean_squared_error(test_Y_t.cpu().numpy().flatten(), test_pred.cpu().numpy().flatten()))

        history["loss"].append(train_loss / len(loader))
        history["mae"].append(test_mae)
        history["rmse"].append(test_rmse)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {history['loss'][-1]:.4f} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f}")

    return history


# ================================================================
# 主程序
# ================================================================
def main():
    print("=" * 60)
    print("DVEPCN 疫情时空预测")
    print("=" * 60)

    # 数据路径
    data_path = r"C:\Users\doudou\Desktop\DVGNN_Project\data\weather_features.csv"
    adj_path = r"C:\Users\doudou\Desktop\DVGNN_Project\data\weather_adj.csv"

    print(f"\n加载数据...")
    features, adj = load_data(data_path, adj_path)
    print(f"数据形状: {features.shape}")
    print(f"邻接矩阵形状: {adj.shape}")

    # 划分数据
    train_X, train_Y, test_X, test_Y = create_sequences(features, seq_len=30, pre_len=6)
    print(f"训练集: {train_X.shape[0]} 样本")
    print(f"测试集: {test_X.shape[0]} 样本")

    # 准备邻接矩阵
    adj_tensor = torch.FloatTensor(scaled_laplacian(adj))
    num_nodes = features.shape[1]

    # 训练模型
    print("\n训练 DVEPCN...")
    model = DVEPCN(1, 1, num_nodes, 30, 6).to(DEVICE)
    history = train_model(model, train_X, train_Y, test_X, test_Y, adj_tensor, epochs=50)

    # 最终评估
    print("\n" + "=" * 60)
    print("最终结果")
    print("=" * 60)
    print(f"MAE:  {history['mae'][-1]:.4f}")
    print(f"RMSE: {history['rmse'][-1]:.4f}")

    # 保存结果
    save_dir = r"C:\Users\doudou\Desktop\DVGNN_Project\results"
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['mae'])
    plt.title('MAE')
    plt.xlabel('Epoch')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history['rmse'])
    plt.title('RMSE')
    plt.xlabel('Epoch')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'epidemic_prediction_results.png'), dpi=150)
    print(f"\n结果图已保存: {save_dir}/epidemic_prediction_results.png")


if __name__ == '__main__':
    main()
