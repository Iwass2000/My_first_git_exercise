# -*- coding: utf-8 -*-
"""
警情数据分析脚本
"""
import pandas as pd
import numpy as np
from datetime import datetime

# 读取警情数据
print("=" * 50)
print("读取警情数据...")
df_警情 = pd.read_excel(r'警情数据.xlsx')

# 获取列名
columns = df_警情.columns.tolist()
print(f"\n列名: {columns}")
print(f"数据形状: {df_警情.shape}")

# 重命名列
df_警情.columns = ['时间', '警情类型', '派出所', '经度', '纬度']

print("\n前5条数据:")
print(df_警情.head())

print("\n数据基本信息:")
print(df_警情.info())

print("\n警情类型分布:")
print(df_警情['警情类型'].value_counts())

# 转换时间列
print("\n处理时间数据...")
df_警情['时间'] = pd.to_datetime(df_警情['时间'], errors='coerce')

# 过滤花果园区域
print("\n过滤花果园区域...")
HUAGUOYUAN_BOUNDS = {
    '经度最小': 106.66,
    '经度最大': 106.69,
    '纬度最小': 26.55,
    '纬度最大': 26.58
}

df_filtered = df_警情[
    (df_警情['经度'] >= HUAGUOYUAN_BOUNDS['经度最小']) &
    (df_警情['经度'] <= HUAGUOYUAN_BOUNDS['经度最大']) &
    (df_警情['纬度'] >= HUAGUOYUAN_BOUNDS['纬度最小']) &
    (df_警情['纬度'] <= HUAGUOYUAN_BOUNDS['纬度最大']) &
    (df_警情['时间'].notna())
].copy()

print(f"过滤后数据量: {len(df_filtered)} (原始: {len(df_警情)})")

print("\n时间范围:")
print(f"最早: {df_filtered['时间'].min()}")
print(f"最晚: {df_filtered['时间'].max()}")

print("\n按类型统计:")
print(df_filtered['警情类型'].value_counts())

# 读取POI数据
print("\n" + "=" * 50)
print("读取POI数据...")
df_poi = pd.read_csv(r'poi_data.csv')
print(f"POI数据形状: {df_poi.shape}")
print(f"POI列名: {df_poi.columns.tolist()}")

# 过滤花果园区域POI
df_poi_filtered = df_poi[
    (df_poi['经度'] >= HUAGUOYUAN_BOUNDS['经度最小']) &
    (df_poi['经度'] <= HUAGUOYUAN_BOUNDS['经度最大']) &
    (df_poi['纬度'] >= HUAGUOYUAN_BOUNDS['纬度最小']) &
    (df_poi['纬度'] <= HUAGUOYUAN_BOUNDS['纬度最大'])
].copy()
print(f"花果园区域POI数量: {len(df_poi_filtered)}")

if '大类' in df_poi_filtered.columns:
    print("\nPOI大类分布:")
    print(df_poi_filtered['大类'].value_counts().head(10))

# 读取天气数据
print("\n" + "=" * 50)
print("读取天气数据...")
df_weather_2024 = pd.read_csv(r'history_weather_57816_2024.csv')
df_weather_2025 = pd.read_csv(r'history_weather_57816_2025.csv')

print(f"2024天气数据: {df_weather_2024.shape}")
print(f"2025天气数据: {df_weather_2025.shape}")
print(f"天气数据列名: {df_weather_2024.columns.tolist()}")
print("\n2024天气数据样例:")
print(df_weather_2024.head())

print("\n数据分析完成!")
