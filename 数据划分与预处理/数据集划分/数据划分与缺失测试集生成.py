"""
脚本1：数据划分与缺失测试集生成（多标签分层版 + 真实分隔符修复）
功能：
1. 从原始数据集中划分70%训练集、30%测试集（多标签分层，确保每个志愿服务类型在训练集中有正例）
2. 为测试集创建4个版本：无缺失、轻度缺失、中度缺失、重度缺失
3. 修复：使用正确的分隔符 '┋' 和正确的标签名 '急救援助'
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 尝试导入多标签分层工具
try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    HAS_ITERSTRAT = True
except ImportError:
    HAS_ITERSTRAT = False
    print("⚠️ 警告: 未安装 'iterative-stratification'，将使用普通分层（仅按最稀有标签）")
    print("   建议运行: pip install iterative-stratification")

# ========================
# 配置参数
# ========================
INPUT_FILE = "original_data.xlsx"
OUTPUT_DIR = "./data_splits/"

# 缺失率设置
MISSING_RATES = {
    '无缺失': 0.0,
    '轻度缺失': 0.15,
    '中度缺失': 0.35,
    '重度缺失': 0.55
}

# 特征列
FEATURE_COLUMNS = [
    '年级', '专业', '政治面貌', '兴趣爱好', '空余时间',
    '近两年参与志愿服务次数', '过往参与志愿服务感受', '最希望得到的回报',
    '未来参与志愿服务意愿', '你认为你对志愿服务了解吗', 
    '外界(比如家人、学校、同学、组织)对你参与志愿服务产生了什么影响',
    '最不想参与的志愿服务类型'
]

TARGET_COLUMN = '想参与的志愿服务类型'

# ✅ 完全匹配问卷选项（注意：是“急救援助”，不是“急救助援”）
SERVICE_TYPES = [
    '社区服务',
    '教育支持',
    '环境保护',
    '健康与医疗',
    '急救援助',        # ←←← 关键修正！
    '文化与艺术',
    '体育赛事'
]

TRAIN_SIZE = 0.7
TEST_SIZE = 0.3
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================
# 辅助函数：解析多标签字符串（使用正确分隔符 '┋'）
# ========================
def parse_service_types(service_str):
    """将 '社区服务┋教育支持' 转为 [1,1,0,0,0,0,0]"""
    if pd.isna(service_str) or service_str == '' or service_str == '无':
        return [0] * len(SERVICE_TYPES)
    # ✅ 关键修正：使用 '┋' 作为分隔符（来自你的实际数据）
    services = str(service_str).split('┋')
    return [1 if t in services else 0 for t in SERVICE_TYPES]

# ========================
# 1. 读取原始数据
# ========================
print("="*80)
print("1. 读取原始数据")
print("="*80)

df = pd.read_excel(INPUT_FILE)
print(f"原始数据形状: {df.shape}")

# 检查ID列（假设第一列是ID，如'序号'等）
if df.columns[0] not in FEATURE_COLUMNS and df.columns[0] != TARGET_COLUMN:
    id_column = df.columns[0]
    print(f"检测到ID列: '{id_column}'")
else:
    id_column = None

# 处理 -1 为 NaN
print("\n处理缺失值标记（-1 -> NaN）...")
for col in df.columns:
    if col in FEATURE_COLUMNS or col == TARGET_COLUMN:
        df[col] = df[col].replace([-1, '-1', '"-1"', "'-1'"], np.nan)

print(f"处理后数据形状: {df.shape}")

# ========================
# 2. 多标签分层划分（关键修复）
# ========================
print("\n" + "="*80)
print("2. 多标签分层数据划分（70%训练集，30%测试集）")
print("="*80)

X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].copy()

# 转换为多标签矩阵
y_multilabel = np.array([parse_service_types(s) for s in y])
print(f"多标签目标形状: {y_multilabel.shape}")
global_pos_counts = y_multilabel.sum(axis=0)
print(f"全数据集各标签正例数: {dict(zip(SERVICE_TYPES, global_pos_counts))}")

# 检查是否有标签全局为0
zero_labels = [i for i, cnt in enumerate(global_pos_counts) if cnt == 0]
if zero_labels:
    print("⚠️ 警告：以下志愿服务类型在全数据集中无人选择（无法预测）:")
    for i in zero_labels:
        print(f"   - {SERVICE_TYPES[i]}")

# 分层划分
if HAS_ITERSTRAT and len(zero_labels) < len(SERVICE_TYPES):
    # 使用专业多标签分层
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(msss.split(X, y_multilabel))
elif global_pos_counts.min() > 0:
    # 退化方案：按最稀有标签分层
    rarest_label = np.argmin(global_pos_counts)
    stratify_y = y_multilabel[:, rarest_label]
    print(f"⚠️ 使用普通分层（按最稀有标签: {SERVICE_TYPES[rarest_label]}）")
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, stratify=stratify_y
    )
else:
    # 极端情况：所有标签都冷门，只能随机划分
    print("⚠️ 所有标签均极冷门，使用随机划分")
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

X_train = X.iloc[train_idx].reset_index(drop=True)
X_test = X.iloc[test_idx].reset_index(drop=True)
y_train = y.iloc[train_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)

# 验证训练集是否包含正例
y_train_ml = np.array([parse_service_types(s) for s in y_train])
train_pos_counts = y_train_ml.sum(axis=0)
print(f"\n训练集各标签正例数: {dict(zip(SERVICE_TYPES, train_pos_counts))}")

# 警告：若训练集某标签无正例（但全局有），说明数据太少
for i, (global_cnt, train_cnt) in enumerate(zip(global_pos_counts, train_pos_counts)):
    if global_cnt > 0 and train_cnt == 0:
        print(f"❗ 严重警告: 标签 '{SERVICE_TYPES[i]}' 在训练集中无正例！模型将无法学习该标签。")

# 保存训练集
train_df = X_train.copy()
train_df[TARGET_COLUMN] = y_train
if id_column:
    train_df.insert(0, id_column, df.loc[train_idx, id_column].values)
train_df.to_excel(os.path.join(OUTPUT_DIR, "train_set.xlsx"), index=False)
print(f"\n✅ 训练集已保存: {OUTPUT_DIR}train_set.xlsx")

# ========================
# 3. 创建不同缺失程度的测试集
# ========================
print("\n" + "="*80)
print("3. 创建不同缺失程度的测试集（每个缺失程度独立生成）")
print("="*80)

def create_missing_test_set(X_test_original, missing_rate, random_state=42):
    X_test_missing = X_test_original.copy()
    if missing_rate == 0.0:
        return X_test_missing
    
    np.random.seed(random_state)
    n_samples, n_features = X_test_missing.shape
    
    valid_positions = [
        (i, j) for i in range(n_samples) for j in range(n_features)
        if pd.notna(X_test_missing.iloc[i, j])
    ]
    
    n_valid = len(valid_positions)
    n_missing_cells = int(n_valid * missing_rate)
    
    if n_missing_cells > 0:
        missing_positions = np.random.choice(n_valid, size=n_missing_cells, replace=False)
        for pos_idx in missing_positions:
            row_idx, col_idx = valid_positions[pos_idx]
            X_test_missing.iloc[row_idx, col_idx] = np.nan
    
    return X_test_missing

RANDOM_STATES = {'无缺失': 42, '轻度缺失': 100, '中度缺失': 200, '重度缺失': 300}
test_sets = {}

for missing_name, missing_rate in MISSING_RATES.items():
    print(f"\n创建 {missing_name} 测试集（缺失率: {missing_rate*100:.0f}%）...")
    
    X_test_missing = create_missing_test_set(
        X_test, missing_rate, random_state=RANDOM_STATES[missing_name]
    )
    
    # 保存
    test_df = X_test_missing.copy()
    test_df[TARGET_COLUMN] = y_test
    if id_column:
        test_df.insert(0, id_column, df.loc[test_idx, id_column].values)
    output_file = os.path.join(OUTPUT_DIR, f"test_set_{missing_name}.xlsx")
    test_df.to_excel(output_file, index=False)
    test_sets[missing_name] = X_test_missing
    
    actual_rate = test_df[FEATURE_COLUMNS].isna().sum().sum() / test_df[FEATURE_COLUMNS].size
    print(f"  实际缺失率: {actual_rate*100:.2f}%")
    print(f"  ✅ 已保存: {output_file}")

# ========================
# 4. 保存统计信息
# ========================
stats_data = {
    '数据集': ['训练集'] + [f'测试集_{name}' for name in MISSING_RATES.keys()],
    '样本数': [len(X_train)] + [len(X_test)] * len(MISSING_RATES),
    '缺失率': [0.0] + list(MISSING_RATES.values())
}
stats_df = pd.DataFrame(stats_data)
stats_df.to_excel(os.path.join(OUTPUT_DIR, "data_statistics.xlsx"), index=False)
print(f"\n✅ 数据统计已保存: {OUTPUT_DIR}data_statistics.xlsx")

print("\n" + "="*80)
print("✅ 数据划分完成！")
print("="*80)
print(f"输出目录: {OUTPUT_DIR}")
print("生成文件:")
print("  - train_set.xlsx")
for name in MISSING_RATES.keys():
    print(f"  - test_set_{name}.xlsx")
print("  - data_statistics.xlsx")