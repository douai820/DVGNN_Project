# -*- coding: utf-8 -*-
"""
DVEPCNModel: 动态疫情传播卷积网络

利用动态传播矩阵进行时空疫情预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConv(nn.Module):
    """时间卷积层"""
    def __init__(self, c_in, c_out, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out * 2, (kernel, 1), padding=(kernel//2, 0))

    def forward(self, x):
        x = self.conv(x)
        x1, x2 = x.chunk(2, dim=1)
        return torch.tanh(x1) * torch.sigmoid(x2)


class ChebyshevConv(nn.Module):
    """Chebyshev图卷积"""
    def __init__(self, c_in, c_out, num_regions, K=3):
        super().__init__()
        self.conv = nn.Conv2d(c_in * K, c_out, 1)
        self.K = K
        self.num_regions = num_regions

    def forward(self, x, adj):
        """
        x: [B, C, N, T]
        adj: [N, N] 归一化邻接矩阵
        """
        B, C, N, T = x.shape

        # 构建Chebyshev多项式
        Ls = []
        L1 = adj
        L0 = torch.eye(N).repeat(B, 1, 1).to(x.device)
        Ls.append(L0)
        Ls.append(L1)

        for k in range(2, self.K):
            L2 = 2 * torch.matmul(adj, L1) - L0
            L0, L1 = L1, L2
            Ls.append(L2)

        Lap = torch.stack(Ls, dim=1)  # [B, K, N, N]
        x = torch.einsum('bcnl,bknq->bckql', x, Lap).contiguous()
        x = x.view(B, -1, N, T)
        return self.conv(x)


class TemporalAttention(nn.Module):
    """时间注意力层"""
    def __init__(self, c_in, num_regions):
        super().__init__()
        self.conv_q = nn.Conv2d(c_in, 1, 1)
        self.conv_k = nn.Conv2d(num_regions, 1, 1)
        self.w = nn.Parameter(torch.rand(num_regions, c_in))
        self.b = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.w)

    def forward(self, x):
        """x: [B, C, N, T]"""
        f1 = self.conv_q(x.permute(0, 1, 3, 2)).squeeze()  # [B, T, N]
        f2 = self.conv_k(x.permute(0, 2, 1, 3)).squeeze()   # [B, C, T]

        logits = torch.sigmoid(torch.matmul(torch.matmul(f1, self.w), f2) + self.b)
        coefs = torch.softmax(logits, dim=-1)
        return coefs


class SpatioTemporalBlock(nn.Module):
    """时空块"""
    def __init__(self, c_in, c_out, num_regions, K=3):
        super().__init__()
        self.gcn = ChebyshevConv(c_in, c_out, num_regions, K)
        self.tc = TemporalConv(c_out, c_out)
        self.tatt = TemporalAttention(c_out, num_regions)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x, adj):
        """
        x: [B, C, N, T]
        adj: [N, N]
        """
        x = self.gcn(x, adj)
        x = self.tc(x)
        T_coef = self.tatt(x)
        x = torch.einsum('bcnl,blq->bcnq', x, T_coef)
        return self.bn(x)


class DVEPCNModel(nn.Module):
    """
    动态疫情传播卷积网络

    预测各地区未来感染人数
    """

    def __init__(self, c_in, c_out, num_regions, seq_len, pre_len, K=3):
        super().__init__()
        self.seq_len = seq_len
        self.pre_len = pre_len
        self.num_regions = num_regions

        self.block1 = SpatioTemporalBlock(c_in, 32, num_regions, K)
        self.block2 = SpatioTemporalBlock(32, 32, num_regions, K)
        self.fc = nn.Linear(32, pre_len)

        # 可学习传播矩阵参数
        self.A_hat = nn.Parameter(torch.randn(num_regions, num_regions) * 0.01)

    def forward(self, x, adj):
        """
        x: [B, C, N, T] 输入特征
        adj: [N, N] 基础邻接矩阵
        """
        # 融合可学习参数与基础邻接
        A = adj + self.A_hat
        D = 1.0 / (torch.sum(A, dim=-1) + 1e-10)
        D = torch.diag_embed(D)
        A = torch.matmul(D, A)

        # 时空块
        x = torch.relu(self.block1(x, A))
        x = torch.relu(self.block2(x, A))

        # 时间池化 + 输出
        x = torch.mean(x, dim=-1)  # [B, 32, N]
        x = x.permute(0, 2, 1)    # [B, N, 32]

        B = x.shape[0]
        x = x.reshape(B * self.num_regions, -1)
        x = self.fc(x)
        x = x.reshape(B, self.num_regions, self.pre_len)

        return x  # [B, N, pre_len]
