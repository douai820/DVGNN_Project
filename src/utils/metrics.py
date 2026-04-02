# -*- coding: utf-8 -*-
"""
评估指标
"""

import numpy as np


def mae(y_true, y_pred):
    """平均绝对误差"""
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    """均方根误差"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mape(y_true, y_pred):
    """平均百分比误差"""
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100


def evaluate(y_true, y_pred):
    """综合评估"""
    return {
        'MAE': mae(y_true, y_pred),
        'RMSE': rmse(y_true, y_pred),
        'MAPE': mape(y_true, y_pred)
    }
