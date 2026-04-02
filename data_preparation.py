# -*- coding: utf-8 -*-
"""
数据预处理脚本
将示例时空数据（气象数据/空气质量数据）转换为 DVGNN 所需格式
"""

import os
import sys
import numpy as np
import pandas as pd
from glob import glob
from sklearn.preprocessing import StandardScaler

# 修复 Windows 终端编码问题
sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# 配置区 - 可修改
# ============================================================
SOURCE_DATA_TYPE = "weather"   # "weather" 或 "air_quality"
BASE_PATH = r"C:\Users\doudou\Desktop\相关资料\相关资料\时空项目_示例数据"
OUTPUT_PATH = r"C:\Users\doudou\Desktop\DVGNN_Project\data"

# 地理距离阈值（km）- 超过此距离的站点不连接
DISTANCE_THRESHOLD_KM = 500

# 用于控制节点数量（站点太多会太慢，先用少量测试）
MAX_STATIONS = 30
# ============================================================


def haversine_distance(lat1, lon1, lat2, lon2):
    """计算两点之间的地理距离（km）"""
    R = 6371  # 地球半径 km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def load_weather_data(base_path, max_stations=30):
    """加载气象数据并构建时空矩阵"""
    weather_dir = os.path.join(base_path, "气象数据_日度", "2025")
    csv_files = glob(os.path.join(weather_dir, "*.csv"))
    print(f"找到 {len(csv_files)} 个气象站数据文件")

    # 读取所有站点
    stations = []
    for f in csv_files[:max_stations * 3]:  # 先多读一些
        try:
            df = pd.read_csv(f, usecols=["STATION", "DATE", "LATITUDE", "LONGITUDE", "TEMP"])
            if len(df) >= 30:  # 至少30天数据
                df["FILE"] = f
                stations.append(df)
        except Exception as e:
            continue

    # 取前 max_stations 个
    stations = stations[:max_stations]
    print(f"使用 {len(stations)} 个站点")

    # 获取所有日期
    all_dates = set()
    for df in stations:
        all_dates.update(df["DATE"].unique())
    all_dates = sorted(list(all_dates))
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    n_times = len(all_dates)

    # 构建 (n_times, n_stations) 的温度矩阵
    n_stations = len(stations)
    temp_matrix = np.full((n_times, n_stations), np.nan)
    lats, lons = [], []

    for si, df in enumerate(stations):
        lats.append(df["LATITUDE"].iloc[0])
        lons.append(df["LONGITUDE"].iloc[0])
        for _, row in df.iterrows():
            di = date_to_idx.get(row["DATE"])
            if di is not None:
                try:
                    temp_matrix[di, si] = float(row["TEMP"])
                except:
                    pass

    # 填充缺失值（线性插值）
    for si in range(n_stations):
        mask = np.isnan(temp_matrix[:, si])
        if mask.any():
            valid = np.where(~mask)[0]
            if len(valid) > 1:
                temp_matrix[:, si] = np.interp(
                    np.arange(n_times), valid, temp_matrix[valid, si]
                )

    # 归一化
    scaler = StandardScaler()
    temp_matrix = scaler.fit_transform(temp_matrix)

    # 构建邻接矩阵（地理距离）
    adj = np.zeros((n_stations, n_stations))
    for i in range(n_stations):
        for j in range(n_stations):
            if i != j:
                d = haversine_distance(lats[i], lons[i], lats[j], lons[j])
                if d < DISTANCE_THRESHOLD_KM:
                    adj[i, j] = 1

    print(f"数据矩阵形状: {temp_matrix.shape} (时间步 x 站点)")
    print(f"邻接矩阵: {adj.sum()}/{n_stations*n_stations} 条边")

    return temp_matrix, adj, lats, lons, all_dates


def load_air_quality_data(base_path, max_stations=30):
    """加载空气质量数据"""
    aq_dir = os.path.join(base_path, "空气质量数据_日度", "中国", "20251209")
    csv_files = glob(os.path.join(aq_dir, "*.csv"))
    print(f"找到 {len(csv_files)} 个城市空气质量数据")

    cities = []
    for f in csv_files[:max_stations * 3]:
        try:
            df = pd.read_csv(f)
            if "aqi" in df.columns and len(df) >= 30:
                df["FILE"] = f
                cities.append(df)
        except Exception as e:
            continue

    cities = cities[:max_stations]
    print(f"使用 {len(cities)} 个城市")

    all_dates = set()
    for df in cities:
        all_dates.update(df["date"].unique() if "date" in df.columns else [])
    all_dates = sorted(list(all_dates))
    if not all_dates:
        print("警告: 未找到日期列，尝试其他方式")
        return None, None, None, None, None
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    n_times = len(all_dates)

    n_cities = len(cities)
    aqi_matrix = np.full((n_times, n_cities), np.nan)

    for ci, df in enumerate(cities):
        date_col = "date" if "date" in df.columns else df.columns[0]
        aqi_col = "aqi" if "aqi" in df.columns else df.columns[-1]
        for _, row in df.iterrows():
            try:
                di = date_to_idx.get(row[date_col])
                if di is not None:
                    aqi_matrix[di, ci] = float(row[aqi_col])
            except:
                pass

    # 填充缺失值
    for ci in range(n_cities):
        mask = np.isnan(aqi_matrix[:, ci])
        if mask.any():
            valid = np.where(~mask)[0]
            if len(valid) > 1:
                aqi_matrix[:, ci] = np.interp(
                    np.arange(n_times), valid, aqi_matrix[valid, ci]
                )

    # 归一化
    scaler = StandardScaler()
    aqi_matrix = scaler.fit_transform(aqi_matrix)

    # 邻接矩阵 - 全部连接（城市数据用相关性构建）
    adj = np.ones((n_cities, n_cities)) - np.eye(n_cities)

    return aqi_matrix, adj, None, None, all_dates


def save_for_dvgnn(matrix, adj, data_name, output_path):
    """保存为 DVGNN 所需格式"""
    os.makedirs(output_path, exist_ok=True)

    # 保存时序矩阵 CSV (行=时间步，列=节点)
    csv_path = os.path.join(output_path, f"{data_name}_features.csv")
    pd.DataFrame(matrix).to_csv(csv_path, index=False)
    print(f"时序矩阵已保存: {csv_path}  shape={matrix.shape}")

    # 保存邻接矩阵 CSV
    adj_path = os.path.join(output_path, f"{data_name}_adj.csv")
    pd.DataFrame(adj).to_csv(adj_path, index=False, header=False)
    print(f"邻接矩阵已保存: {adj_path}  边数={int(adj.sum())}")

    return csv_path, adj_path


def main():
    print("=" * 60)
    print("DVGNN 数据预处理")
    print("=" * 60)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    if SOURCE_DATA_TYPE == "weather":
        print("\n>>> 加载气象数据...")
        matrix, adj, lats, lons, dates = load_weather_data(
            BASE_PATH, max_stations=MAX_STATIONS
        )
        data_name = "weather"
    elif SOURCE_DATA_TYPE == "air_quality":
        print("\n>>> 加载空气质量数据...")
        matrix, adj, _, _, dates = load_air_quality_data(
            BASE_PATH, max_stations=MAX_STATIONS
        )
        data_name = "air_quality"
    else:
        raise ValueError(f"未知数据类型: {SOURCE_DATA_TYPE}")

    if matrix is None:
        print("数据加载失败！")
        return

    csv_path, adj_path = save_for_dvgnn(matrix, adj, data_name, OUTPUT_PATH)

    print("\n" + "=" * 60)
    print("✅ 数据预处理完成！")
    print(f"   时序特征: {csv_path}")
    print(f"   邻接矩阵: {adj_path}")
    print(f"   节点数: {matrix.shape[1]}")
    print(f"   时间步: {matrix.shape[0]}")
    print("=" * 60)
    print("\n下一步: 运行 graph_generation 生成动态邻接矩阵")
    print("或直接在 prediction 中使用静态邻接矩阵进行预测")


if __name__ == "__main__":
    main()
