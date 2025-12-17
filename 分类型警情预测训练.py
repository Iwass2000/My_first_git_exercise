# -*- coding: utf-8 -*-
"""
警情预测系统 - 分类型预测版本
支持按警情类型(道路交通、打架斗殴、盗窃)分别预测
增强POI特征细分
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("警情预测系统 - 分类型预测版本")
print("="*80)

# ===================== 配置参数 =====================
HUAGUOYUAN_BOUNDS = {
    '经度最小': 106.66,
    '经度最大': 106.69,
    '纬度最小': 26.55,
    '纬度最大': 26.58
}

# 网格配置: 300米x300米
GRID_SIZE = 0.003
GRID_ROWS = int((HUAGUOYUAN_BOUNDS['纬度最大'] - HUAGUOYUAN_BOUNDS['纬度最小']) / GRID_SIZE) + 1
GRID_COLS = int((HUAGUOYUAN_BOUNDS['经度最大'] - HUAGUOYUAN_BOUNDS['经度最小']) / GRID_SIZE) + 1

print(f"\n网格配置: {GRID_ROWS} x {GRID_COLS} = {GRID_ROWS * GRID_COLS} 个网格")

# 警情类型
CRIME_TYPES = ['道路交通', '打架斗殴', '盗窃']

# ===================== 1. 数据加载 =====================
print("\n" + "="*80)
print("步骤1: 数据加载")
print("="*80)

# 加载警情数据
df_警情 = pd.read_excel('警情数据.xlsx')
df_警情.columns = ['时间', '警情类型', '派出所', '经度', '纬度']
df_警情['时间'] = pd.to_datetime(df_警情['时间'], errors='coerce')

# 过滤区域
df_警情 = df_警情[
    (df_警情['经度'] >= HUAGUOYUAN_BOUNDS['经度最小']) &
    (df_警情['经度'] <= HUAGUOYUAN_BOUNDS['经度最大']) &
    (df_警情['纬度'] >= HUAGUOYUAN_BOUNDS['纬度最小']) &
    (df_警情['纬度'] <= HUAGUOYUAN_BOUNDS['纬度最大']) &
    (df_警情['时间'].notna())
].copy()

print(f"警情数据: {len(df_警情)} 条")
print("\n警情类型分布:")
for crime_type in CRIME_TYPES:
    count = (df_警情['警情类型'] == crime_type).sum()
    print(f"  {crime_type}: {count} 条 ({count/len(df_警情)*100:.1f}%)")

# 加载POI数据
df_poi = pd.read_csv('poi_data.csv')
df_poi = df_poi[
    (df_poi['经度'] >= HUAGUOYUAN_BOUNDS['经度最小']) &
    (df_poi['经度'] <= HUAGUOYUAN_BOUNDS['经度最大']) &
    (df_poi['纬度'] >= HUAGUOYUAN_BOUNDS['纬度最小']) &
    (df_poi['纬度'] <= HUAGUOYUAN_BOUNDS['纬度最大'])
].copy()

print(f"\nPOI数据: {len(df_poi)} 个")

# POI类别统计
if '大类' in df_poi.columns:
    print("\nPOI大类分布:")
    poi_counts = df_poi['大类'].value_counts()
    for poi_type, count in poi_counts.head(10).items():
        print(f"  {poi_type}: {count}")

# 加载天气数据
df_weather_2024 = pd.read_csv('history_weather_57816_2024.csv')
df_weather_2025 = pd.read_csv('history_weather_57816_2025.csv')
df_weather = pd.concat([df_weather_2024, df_weather_2025], ignore_index=True)
df_weather.columns = ['日期', '最高温', '最低温', '天气', '风力风向', '空气质量']
df_weather['日期'] = pd.to_datetime(df_weather['日期'].str.split(' ').str[0])
df_weather['平均温度'] = df_weather['最高温'].str.extract(r'(\d+)').astype(float)
df_weather['最低温度'] = df_weather['最低温'].str.extract(r'(\d+)').astype(float)

print(f"\n天气数据: {len(df_weather)} 天")

# ===================== 2. 网格化处理 =====================
print("\n" + "="*80)
print("步骤2: 网格化与POI特征提取")
print("="*80)

def get_grid_id(lon, lat):
    col = int((lon - HUAGUOYUAN_BOUNDS['经度最小']) / GRID_SIZE)
    row = int((lat - HUAGUOYUAN_BOUNDS['纬度最小']) / GRID_SIZE)
    col = min(col, GRID_COLS - 1)
    row = min(row, GRID_ROWS - 1)
    return row * GRID_COLS + col

def get_grid_center(grid_id):
    """获取网格中心坐标"""
    grid_row = grid_id // GRID_COLS
    grid_col = grid_id % GRID_COLS
    center_lon = HUAGUOYUAN_BOUNDS['经度最小'] + (grid_col + 0.5) * GRID_SIZE
    center_lat = HUAGUOYUAN_BOUNDS['纬度最小'] + (grid_row + 0.5) * GRID_SIZE
    return center_lon, center_lat

# 为警情数据添加网格ID
df_警情['网格ID'] = df_警情.apply(lambda x: get_grid_id(x['经度'], x['纬度']), axis=1)

# ===================== 3. POI特征细分提取 =====================
print("\n计算POI细分特征...")

# 定义重点POI类别
POI_CATEGORIES = {
    '餐饮服务': ['餐饮服务'],
    '住宅服务': ['住宅服务', '住宅小区'],
    '医疗保健': ['医疗保健服务'],
    '公司企业': ['公司企业'],
    '购物服务': ['购物服务'],
    '科教文化': ['科教文化服务'],
    '交通设施': ['交通设施服务'],
    '金融保险': ['金融保险服务'],
    '生活服务': ['生活服务'],
    '体育休闲': ['体育休闲服务']
}

def get_poi_features(grid_id, df_poi, radius=0.3):
    """计算网格的POI特征(细分统计)"""
    center_lon, center_lat = get_grid_center(grid_id)

    # 计算距离
    df_poi['距离'] = np.sqrt(
        ((df_poi['经度'] - center_lon) * 111) ** 2 +
        ((df_poi['纬度'] - center_lat) * 111) ** 2
    )

    nearby_poi = df_poi[df_poi['距离'] <= radius]

    features = {
        'poi总数': len(nearby_poi),
        'poi密度': len(nearby_poi) / (radius ** 2 * np.pi) if radius > 0 else 0
    }

    # 按类别统计
    if len(nearby_poi) > 0 and '大类' in df_poi.columns:
        for category_name, category_keywords in POI_CATEGORIES.items():
            count = 0
            for keyword in category_keywords:
                count += nearby_poi['大类'].str.contains(keyword, na=False).sum()
            features[f'poi_{category_name}'] = count
    else:
        for category_name in POI_CATEGORIES.keys():
            features[f'poi_{category_name}'] = 0

    return features

# 计算所有活跃网格的POI特征
active_grids = df_警情['网格ID'].unique()
print(f"活跃网格数: {len(active_grids)}")

poi_features_dict = {}
for i, grid_id in enumerate(active_grids):
    if (i + 1) % 20 == 0:
        print(f"  处理进度: {i+1}/{len(active_grids)}")
    poi_features_dict[grid_id] = get_poi_features(grid_id, df_poi)

print("POI特征提取完成")

# ===================== 4. 按类型聚合警情 =====================
print("\n" + "="*80)
print("步骤3: 按警情类型时空聚合")
print("="*80)

# 按小时聚合
df_警情['小时标识'] = df_警情['时间'].dt.floor('H')

# 为每种警情类型创建数据框
crime_dfs = {}

for crime_type in CRIME_TYPES:
    print(f"\n处理 {crime_type}...")

    df_type = df_警情[df_警情['警情类型'] == crime_type]

    # 按网格和小时聚合
    hourly_count = df_type.groupby(['网格ID', '小时标识']).size().reset_index(name='警情数量')

    # 创建完整时空框架
    time_min = df_警情['小时标识'].min()
    time_max = df_警情['小时标识'].max()
    all_hours = pd.date_range(start=time_min, end=time_max, freq='H')

    framework = []
    for grid in active_grids:
        for hour in all_hours:
            framework.append({'网格ID': grid, '小时标识': hour})

    df_full = pd.DataFrame(framework)
    df_full = df_full.merge(hourly_count, on=['网格ID', '小时标识'], how='left')
    df_full['警情数量'] = df_full['警情数量'].fillna(0)

    crime_dfs[crime_type] = df_full
    print(f"  {crime_type} 数据点: {len(df_full)}")

# ===================== 5. 特征工程 =====================
print("\n" + "="*80)
print("步骤4: 特征工程")
print("="*80)

def add_features(df, crime_type, poi_features_dict):
    """为数据框添加特征"""
    # 时间特征
    df['时间'] = df['小时标识']
    df['小时'] = df['时间'].dt.hour
    df['星期'] = df['时间'].dt.dayofweek
    df['日期'] = df['时间'].dt.date
    df['月'] = df['时间'].dt.month
    df['是否周末'] = (df['星期'] >= 5).astype(int)
    df['早高峰'] = ((df['小时'] >= 7) & (df['小时'] <= 9) & (df['是否周末'] == 0)).astype(int)
    df['晚高峰'] = ((df['小时'] >= 17) & (df['小时'] <= 19) & (df['是否周末'] == 0)).astype(int)
    df['深夜'] = ((df['小时'] >= 22) | (df['小时'] <= 5)).astype(int)

    # POI特征
    poi_features_df = pd.DataFrame.from_dict(poi_features_dict, orient='index')
    poi_features_df['网格ID'] = poi_features_df.index
    poi_features_df = poi_features_df.reset_index(drop=True)
    df = df.merge(poi_features_df, on='网格ID', how='left')
    df = df.fillna(0)

    # 天气特征
    df['日期_key'] = df['日期']
    df_weather['日期_key'] = df_weather['日期'].dt.date
    df = df.merge(
        df_weather[['日期_key', '平均温度', '最低温度', '天气']],
        on='日期_key',
        how='left'
    )
    df['平均温度'] = df['平均温度'].fillna(df['平均温度'].mean())
    df['最低温度'] = df['最低温度'].fillna(df['最低温度'].mean())

    # 天气类型编码
    le_weather = LabelEncoder()
    df['天气编码'] = le_weather.fit_transform(df['天气'].fillna('晴'))

    # 历史统计特征
    df = df.sort_values(['网格ID', '时间']).reset_index(drop=True)

    for window in [1, 3, 6, 24]:
        col_name = f'过去{window}h警情'
        df[col_name] = df.groupby('网格ID')['警情数量'].transform(
            lambda x: x.rolling(window=window, min_periods=1).sum().shift(1)
        )

    df['同时段历史均值'] = df.groupby(['网格ID', '小时'])['警情数量'].transform(
        lambda x: x.expanding().mean().shift(1)
    )

    # 网格活跃度
    grid_activity = df.groupby('网格ID')['警情数量'].mean().to_dict()
    df['网格活跃度'] = df['网格ID'].map(grid_activity)

    return df, le_weather, grid_activity

# 为每种警情类型添加特征
models = {}
metadata = {}

for crime_type in CRIME_TYPES:
    print(f"\n处理 {crime_type} 的特征...")
    df, le_weather, grid_activity = add_features(crime_dfs[crime_type], crime_type, poi_features_dict)
    crime_dfs[crime_type] = df
    metadata[crime_type] = {
        'le_weather': le_weather,
        'grid_activity': grid_activity
    }

# ===================== 6. 模型训练 =====================
print("\n" + "="*80)
print("步骤5: 分类型模型训练")
print("="*80)

# 特征列
feature_cols = [
    '小时', '星期', '是否周末', '月',
    '早高峰', '晚高峰', '深夜',
    '网格ID',
    'poi总数', 'poi密度',
    'poi_餐饮服务', 'poi_住宅服务', 'poi_医疗保健',
    'poi_公司企业', 'poi_购物服务', 'poi_科教文化',
    'poi_交通设施', 'poi_金融保险', 'poi_生活服务', 'poi_体育休闲',
    '平均温度', '最低温度', '天气编码',
    '过去1h警情', '过去3h警情', '过去6h警情', '过去24h警情',
    '同时段历史均值', '网格活跃度'
]

print(f"\n特征数: {len(feature_cols)}")

for crime_type in CRIME_TYPES:
    print(f"\n{'='*80}")
    print(f"训练 {crime_type} 模型")
    print(f"{'='*80}")

    df = crime_dfs[crime_type]

    # 准备数据
    df_model = df[feature_cols + ['警情数量']].iloc[24*7:].dropna()

    X = df_model[feature_cols]
    y = df_model['警情数量']

    print(f"训练数据: {len(X)} 条")
    print(f"非零警情占比: {(y > 0).mean():.2%}")

    # 时序划分
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # 训练LightGBM
    model = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0)

    # 评估
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n评估结果:")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2:   {r2:.4f}")

    # 保存模型
    models[crime_type] = model

# ===================== 7. 保存模型 =====================
print("\n" + "="*80)
print("步骤6: 保存模型")
print("="*80)

# 保存所有模型
with open('models_by_type.pkl', 'wb') as f:
    pickle.dump(models, f)

# 保存配置
with open('models_config.pkl', 'wb') as f:
    pickle.dump({
        'feature_cols': feature_cols,
        'crime_types': CRIME_TYPES,
        'grid_size': GRID_SIZE,
        'grid_rows': GRID_ROWS,
        'grid_cols': GRID_COLS,
        'bounds': HUAGUOYUAN_BOUNDS,
        'poi_features_dict': poi_features_dict,
        'metadata': metadata,
        'poi_categories': POI_CATEGORIES
    }, f)

# 保存网格中心坐标(用于地图展示)
grid_centers = {}
for grid_id in active_grids:
    grid_centers[grid_id] = get_grid_center(grid_id)

with open('grid_centers.pkl', 'wb') as f:
    pickle.dump(grid_centers, f)

print("模型已保存:")
print("  - models_by_type.pkl (分类型模型)")
print("  - models_config.pkl (配置文件)")
print("  - grid_centers.pkl (网格中心坐标)")

print("\n" + "="*80)
print("训练完成!")
print("="*80)
