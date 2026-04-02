# -*- coding: utf-8 -*-
"""将CSV数据转换为npz格式供run_prediction.py使用"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import os

DATA_DIR = r"C:\Users\doudou\Desktop\DVGNN_Project\data"

# 加载
features = pd.read_csv(os.path.join(DATA_DIR, "weather_features.csv")).values  # (T, N)
adj = pd.read_csv(os.path.join(DATA_DIR, "weather_adj.csv"), header=None).values  # (N, N)

T, N = features.shape
print(f"数据: {features.shape}, 邻接: {adj.shape}")

# 转换为 (T, N, 1) 格式 - 单特征通道
data = np.zeros((T, N, 1))
for t in range(T):
    for n in range(N):
        data[t, n, 0] = features[t, n]

print(f"转换后: {data.shape}")

# 保存为npz - 和原始DVGNN格式一致
out_path = os.path.join(DATA_DIR, "weather.npz")
np.savez_compressed(out_path, data=data)
print(f"已保存: {out_path}")

# 同时复制adj
adj_out = os.path.join(DATA_DIR, "weather_adj_matrix.csv")
pd.DataFrame(adj).to_csv(adj_out, index=False, header=False)
print(f"邻接矩阵: {adj_out}")
