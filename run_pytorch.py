# -*- coding: utf-8 -*-
"""DVGNN PyTorch 版本 - 气象数据时空预测"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os, time
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")


# ================================================================
# 数据
# ================================================================
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    d = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return R * 2 * np.arcsin(np.sqrt(d))

def load_data(data_dir, n_stations=30, dist_thresh=500):
    weather_dir = os.path.join(data_dir, "气象数据_日度", "2025")
    files = [f for f in os.listdir(weather_dir) if f.endswith('.csv')]
    stations = []
    for f in files:
        try:
            df = pd.read_csv(os.path.join(weather_dir, f), usecols=["STATION","DATE","LATITUDE","LONGITUDE","TEMP"])
            if len(df) >= 30: stations.append(df)
        except: pass
        if len(stations) >= n_stations * 3: break
    stations = stations[:n_stations]
    all_dates = sorted(set.union(*[set(s['DATE'].unique()) for s in stations]))
    d2i = {d: i for i, d in enumerate(all_dates)}
    T, N = len(all_dates), len(stations)
    mat = np.full((T, N), np.nan)
    lats, lons = [], []
    for si, df in enumerate(stations):
        lats.append(float(df['LATITUDE'].iloc[0]))
        lons.append(float(df['LONGITUDE'].iloc[0]))
        for _, row in df.iterrows():
            try:
                di = d2i.get(row['DATE'])
                if di is not None:
                    v = float(row['TEMP'])
                    if -100 < v < 100: mat[di, si] = v
            except: pass
    for si in range(N):
        mask = np.isnan(mat[:, si])
        if mask.any():
            v = np.where(~mask)[0]
            if len(v) >= 2: mat[:, si] = np.interp(np.arange(T), v, mat[v, si])
    scaler = StandardScaler()
    mat = scaler.fit_transform(mat)
    adj = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                d = haversine(lats[i], lons[i], lats[j], lons[j])
                if d < dist_thresh: adj[i, j] = 1.0
    d = np.sum(adj, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d + 1e-10))
    L = np.eye(N) - D_inv_sqrt @ adj @ D_inv_sqrt
    return mat, L, N

def make_seqs(features, L, seq_len=30, pre_len=6, train_rate=0.8):
    T, N = features.shape
    gc1 = features @ L
    gc2 = gc1 @ L
    X, Y = [], []
    for i in range(T - seq_len - pre_len + 1):
        x0 = features[i:i+seq_len]
        x1 = gc1[i:i+seq_len]
        x2 = gc2[i:i+seq_len]
        X.append(np.stack([x0, x1, x2], axis=0))  # (3, seq_len, N)
        Y.append(features[i+seq_len:i+seq_len+pre_len].T)  # (N, pre_len)
    X, Y = np.array(X).astype(np.float32), np.array(Y).astype(np.float32)
    n = int(len(X) * train_rate)
    return X[:n], Y[:n], X[n:], Y[n:]

# ================================================================
# 模型
# ================================================================
class GCNLayer(nn.Module):
    def __init__(self, in_ch, out_ch, num_nodes):
        super().__init__()
        self.gc = nn.Conv2d(in_ch, out_ch, 1)
        self.num_nodes = num_nodes
        self.A_hat = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.01)
        
    def forward(self, x, L):
        B, C_in, N, T = x.shape
        # A = L + learnable adjacency
        A = L + self.A_hat
        D = 1.0 / (torch.sum(A, dim=-1) + 1e-10)
        D = torch.diag_embed(D)
        A = torch.matmul(D, A)
        # GCN: A @ x
        x_gc = torch.einsum('nN,bCnT->bCnT', A, x)  # (B, C, N, T)
        return self.gc(x_gc)

class TemporalConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 2, (kernel, 1), padding=(kernel//2, 0))
        
    def forward(self, x):
        x = self.conv(x)
        x1, x2 = x.chunk(2, dim=1)
        return torch.tanh(x1) * torch.sigmoid(x2)

class STBlock(nn.Module):
    def __init__(self, c_in, c_out, num_nodes):
        super().__init__()
        self.gcn = GCNLayer(c_in, c_out, num_nodes)
        self.tc = TemporalConv(c_out, c_out)
        self.bn = nn.BatchNorm2d(c_out)
        
    def forward(self, x, L):
        x = self.gcn(x, L)
        x = self.tc(x)
        return self.bn(x)

class DVGCN(nn.Module):
    def __init__(self, c_in, c_out, num_nodes, seq_len, pre_len):
        super().__init__()
        self.block1 = STBlock(c_in, 32, num_nodes)
        self.block2 = STBlock(32, 32, num_nodes)
        self.fc_out = nn.Linear(32, pre_len)  # pool then project
        
    def forward(self, x, L):
        # x: (B, C, N, T)
        x = torch.relu(self.block1(x, L))  # (B, 32, N, T)
        x = torch.relu(self.block2(x, L))  # (B, 32, N, T)
        # Temporal pooling
        x = torch.mean(x, dim=-1)  # (B, 32, N)
        # Project to pre_len per node: (B, 32, N) -> (B, N, 32) -> (B*N, 32)
        B = x.shape[0]
        x = x.permute(0, 2, 1)  # (B, N, 32)
        x = x.reshape(B * x.shape[1], -1)  # (B*N, 32)
        x = self.fc_out(x)  # (B*N, pre_len)
        x = x.reshape(B, -1, x.shape[-1])  # (B, N, pre_len)
        return x  # (B, N, pre_len)

class GCN_LSTM(nn.Module):
    def __init__(self, c_in, num_nodes, seq_len, pre_len):
        super().__init__()
        self.pre_len = pre_len
        self.gc = nn.Conv2d(c_in, 32, 1)
        self.lstm = nn.LSTM(32 * num_nodes, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(64, num_nodes * pre_len)
        
    def forward(self, x, L):
        B, C, N, T = x.shape
        x = torch.relu(self.gc(x))  # (B, 32, N, T)
        x = x.permute(0, 3, 1, 2).reshape(B, T, -1)  # (B, T, 32*N)
        _, (h, _) = self.lstm(x)
        out = self.fc(h[-1])  # (B, N*pre_len)
        return out.reshape(B, N, self.pre_len)

class GRUModel(nn.Module):
    def __init__(self, num_nodes, seq_len, pre_len):
        super().__init__()
        self.pre_len = pre_len
        self.gru = nn.GRU(num_nodes, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(64, num_nodes * pre_len)
        
    def forward(self, x, L):
        B, C, N, T = x.shape
        # Average over channels to get (B, N, T)
        x = x.mean(dim=1)  # (B, N, T)
        x = x.permute(0, 2, 1)  # (B, T, N)
        _, h = self.gru(x)
        out = self.fc(h[-1])  # (B, N*pre_len)
        return out.reshape(B, N, self.pre_len)

class LinearModel(nn.Module):
    def __init__(self, num_nodes, seq_len, pre_len):
        super().__init__()
        self.pre_len = pre_len
        self.fc = nn.Linear(num_nodes * seq_len, num_nodes * pre_len)
        
    def forward(self, x, L):
        B, C, N, T = x.shape
        x = x.mean(dim=1)  # (B, N, T)
        x = x.reshape(B, -1)  # (B, N*T)
        out = self.fc(x)  # (B, N*pre_len)
        return out.reshape(B, N, self.pre_len)

# ================================================================
# 训练
# ================================================================
def train_model(model, train_X, train_Y, test_X, test_Y, L, epochs=50, lr=0.001, bs=16, name=""):
    train_X_t = torch.FloatTensor(train_X).to(DEVICE)
    train_Y_t = torch.FloatTensor(train_Y).to(DEVICE)
    test_X_t = torch.FloatTensor(test_X).to(DEVICE)
    test_Y_t = torch.FloatTensor(test_Y).to(DEVICE)
    L_t = torch.FloatTensor(L).to(DEVICE)
    loader = DataLoader(TensorDataset(train_X_t, train_Y_t), batch_size=bs, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=lr)
    sch = optim.lr_scheduler.StepLR(opt, 20, 0.5)
    criterion = nn.MSELoss()
    best_mae = float('inf')
    history = {"loss": [], "mae": [], "rmse": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl = 0
        for bx, by in loader:
            opt.zero_grad()
            pred = model(bx, L_t)
            loss = criterion(pred, by)
            loss.backward()
            opt.step()
            tl += loss.item()
        sch.step()
        model.eval()
        with torch.no_grad():
            tp = model(test_X_t, L_t)
            mae = mean_absolute_error(test_Y_t.cpu().numpy().flatten(), tp.cpu().numpy().flatten())
            rmse = np.sqrt(mean_squared_error(test_Y_t.cpu().numpy().flatten(), tp.cpu().numpy().flatten()))
        best_mae = min(best_mae, mae)
        history["loss"].append(tl / max(1, len(loader)))
        history["mae"].append(mae)
        history["rmse"].append(rmse)
        if (ep+1) % 10 == 0 or ep == 0:
            print(f"  {name:18s} Ep{ep+1:3d}/{epochs} | Loss:{tl/len(loader):.4f} MAE:{mae:.4f} RMSE:{rmse:.4f}")
    return best_mae, history, time.time()-t0

# ================================================================
# 主程序
# ================================================================
def main():
    print("=" * 60)
    print("DVGNN PyTorch - 气象数据时空预测")
    print("=" * 60)
    DATA_DIR = r"C:\Users\doudou\Desktop\相关资料\相关资料\时空项目_示例数据"
    
    print("\n>>> Step 1: 加载数据")
    mat, L, N = load_data(DATA_DIR, n_stations=30)
    print(f"  数据: {mat.shape}, 节点: {N}")
    
    print("\n>>> Step 2: 生成序列")
    train_X, train_Y, test_X, test_Y = make_seqs(mat, L, seq_len=30, pre_len=6)
    print(f"  训练: {train_X.shape}, 测试: {test_X.shape}")
    
    print("\n>>> Step 3: 训练模型")
    print(f"  {'模型':<18} {'轮次':>6} | {'损失':>8} {'MAE':>8} {'RMSE':>8} {'耗时':>8}")
    print("  " + "-" * 60)
    
    results = []
    models_cfg = [
        ("DV-GCN (Ours)", DVGCN(3, 1, N, 30, 6)),
        ("GCN-LSTM", GCN_LSTM(3, N, 30, 6)),
        ("GRU", GRUModel(N, 30, 6)),
        ("Linear", LinearModel(N, 30, 6)),
    ]
    
    for name, model in models_cfg:
        model = model.to(DEVICE)
        mae, hist, elapsed = train_model(model, train_X, train_Y, test_X, test_Y, L, 
                                        epochs=50, lr=0.001, bs=16, name=name)
        print(f"  {name:<18} 50/{50} | Best MAE: {mae:.4f} | {elapsed:.1f}s")
        results.append({"name": name, "mae": mae, "rmse": hist["rmse"][-1], "time": elapsed})
    
    print("\n" + "=" * 60)
    print(" 结果汇总")
    print("=" * 60)
    print(f"  {'模型':<18} {'MAE':>10} {'RMSE':>10} {'耗时(s)':>10}")
    print("  " + "-" * 50)
    for r in sorted(results, key=lambda x: x["mae"]):
        print(f"  {r['name']:<18} {r['mae']:>10.4f} {r['rmse']:>10.4f} {r['time']:>10.1f}")
    
    best = min(results, key=lambda x: x["mae"])
    print(f"\n  最佳: {best['name']} (MAE={best['mae']:.4f})")
    
    save_dir = r"C:\Users\doudou\Desktop\DVGNN_Project\results"
    os.makedirs(save_dir, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(save_dir, "pytorch_results.csv"), index=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = [r['name'] for r in results]
    maes = [r['mae'] for r in results]
    rmses = [r['rmse'] for r in results]
    x = np.arange(len(names))
    colors = ['#e74c3c','#3498db','#2ecc71','#f39c12']
    axes[0].bar(x, maes, color=colors)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=30, ha='right')
    axes[0].set_title("Test MAE (lower = better)"); axes[0].grid(True, alpha=0.3)
    for i, v in enumerate(maes): axes[0].text(i, v+0.003, f"{v:.3f}", ha='center', fontsize=9)
    axes[1].bar(x, rmses, color=colors)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=30, ha='right')
    axes[1].set_title("Test RMSE (lower = better)"); axes[1].grid(True, alpha=0.3)
    for i, v in enumerate(rmses): axes[1].text(i, v+0.003, f"{v:.3f}", ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pytorch_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n  图表: {save_dir}\\pytorch_comparison.png")
    print(f"  CSV: {save_dir}\\pytorch_results.csv")
    print("\n完成!")

if __name__ == "__main__":
    main()
