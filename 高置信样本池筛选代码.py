"""
高置信样本池筛选
从训练集中筛选出标签可靠、模型预测置信度高的样本，用于后续规则挖掘和代表性样本选择
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# ========================
# 配置参数
# ========================
TRAIN_DATA_PATH = "独热编码数据/train_set_独热编码.xlsx"  # 训练集结构化数据
OUTPUT_DIR = "./高置信样本池结果/"
CONFIDENCE_THRESHOLD = 0.6  # 置信度阈值：降低到0.6，更宽松
MIN_PREDICTED_PROB = 0.5  # 每个样本至少有一个标签的预测概率≥此值才保留

# 7个志愿类型（根据你的实际列名调整）
VOLUNTEER_TYPES = [
    "社区服务",
    "教育支持", 
    "环境保护",
    "健康与医疗",
    "急救援助",
    "文化与艺术",
    "体育赛事"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================
# 1. 读取训练集数据
# ========================
print("="*80)
print("读取训练集数据...")
print("="*80)

df_train = pd.read_excel(TRAIN_DATA_PATH)

# 显示数据基本信息
print(f"训练集总样本数: {len(df_train)}")
print(f"数据列数: {len(df_train.columns)}")

# 根据实际列名识别标签列（以 target_ 开头）
label_columns = [col for col in df_train.columns if col.startswith('target_')]
feature_columns = [col for col in df_train.columns if not col.startswith('target_')]

print(f"\n特征列数: {len(feature_columns)}")
print(f"标签列数: {len(label_columns)}")
print(f"标签列: {label_columns}")

if len(label_columns) == 0:
    raise ValueError("未找到标签列（应以 target_ 开头），请检查数据列名")

# 验证标签列是否与志愿类型匹配
label_type_mapping = {}
for label_col in label_columns:
    # 提取 target_ 后面的部分
    type_name = label_col.replace('target_', '')
    if type_name in VOLUNTEER_TYPES:
        label_type_mapping[type_name] = label_col
    else:
        print(f"⚠️ 警告：标签列 {label_col} 对应的类型 '{type_name}' 不在预定义列表中")

print(f"\n匹配到的标签类型: {list(label_type_mapping.keys())}")

# 提取特征和标签（按顺序对应 VOLUNTEER_TYPES）
X_train = df_train[feature_columns].values

# 按 VOLUNTEER_TYPES 的顺序提取标签
y_train_list = []
for vol_type in VOLUNTEER_TYPES:
    if vol_type in label_type_mapping:
        y_train_list.append(df_train[label_type_mapping[vol_type]].values.astype(int))
    else:
        # 如果某个类型没有对应的标签列，用全0填充
        print(f"⚠️ 警告：类型 '{vol_type}' 没有对应的标签列，使用全0填充")
        y_train_list.append(np.zeros(len(df_train), dtype=int))

y_train = np.column_stack(y_train_list)

print(f"\n特征维度: {X_train.shape}")
print(f"标签维度: {y_train.shape}")
print(f"每个标签的样本数: {y_train.sum(axis=0)}")
print(f"标签类型: {VOLUNTEER_TYPES}")

# ========================
# 2. 训练多标签分类模型
# ========================
print("\n" + "="*80)
print("训练多标签分类模型（用于评估样本置信度）...")
print("="*80)

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# 使用随机森林作为多标签分类器
base_classifier = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

multi_label_clf = MultiOutputClassifier(base_classifier, n_jobs=-1)
multi_label_clf.fit(X_train_scaled, y_train)

print("模型训练完成")

# ========================
# 3. 计算每个样本的预测概率
# ========================
print("\n" + "="*80)
print("计算每个样本的预测概率...")
print("="*80)

# 获取每个样本对每个标签的预测概率
y_pred_proba = np.array([clf.predict_proba(X_train_scaled)[:, 1] 
                          for clf in multi_label_clf.estimators_]).T

print(f"预测概率矩阵形状: {y_pred_proba.shape}")

# ========================
# 4. 筛选高置信样本（放宽条件）
# ========================
print("\n" + "="*80)
print("筛选高置信样本...")
print("="*80)

high_confidence_indices = []
high_confidence_scores = []

for i in range(len(df_train)):
    true_labels = y_train[i]  # 真实标签（0/1向量）
    pred_proba = y_pred_proba[i]  # 预测概率向量
    
    # 如果真实标签全为0（没有选择任何类型），跳过
    if true_labels.sum() == 0:
        continue
    
    # 计算该样本的真实标签对应的预测概率
    true_label_probs = pred_proba[true_labels == 1]
    
    # 判断标准1：真实标签的平均预测概率≥阈值（主要标准）
    avg_prob_for_true = true_label_probs.mean()
    
    # 判断标准2：至少有一个真实标签的预测概率足够高
    max_prob_for_true = true_label_probs.max()
    
    # 判断标准3：预测概率最高的标签是否在真实标签中（放宽：只要有一个真实标签的预测概率较高即可）
    # 或者：至少有一个真实标签的预测概率排在前3名
    sorted_proba_indices = np.argsort(pred_proba)[::-1]  # 从高到低排序
    top3_predicted = sorted_proba_indices[:3]
    has_true_in_top3 = any(true_labels[idx] == 1 for idx in top3_predicted)
    
    # 放宽的综合判断：满足以下任一条件即可
    # 条件A：真实标签的平均预测概率较高
    # 条件B：至少有一个真实标签的预测概率很高
    # 条件C：预测概率前3名中包含真实标签
    
    condition_A = avg_prob_for_true >= CONFIDENCE_THRESHOLD
    condition_B = max_prob_for_true >= 0.7  # 至少有一个真实标签概率≥0.7
    condition_C = has_true_in_top3 and max_prob_for_true >= 0.5
    
    if condition_A or condition_B or condition_C:
        high_confidence_indices.append(i)
        high_confidence_scores.append({
            'index': i,
            'avg_prob_for_true': avg_prob_for_true,
            'max_prob_for_true': max_prob_for_true,
            'max_prob_overall': pred_proba.max(),
            'num_true_labels': true_labels.sum(),
            'has_true_in_top3': has_true_in_top3
        })

print(f"高置信样本数: {len(high_confidence_indices)} / {len(df_train)}")
print(f"高置信样本比例: {len(high_confidence_indices)/len(df_train)*100:.2f}%")

# 如果筛选出的样本还是太少，进一步放宽条件
if len(high_confidence_indices) < len(df_train) * 0.3:  # 如果少于30%
    print(f"\n⚠️ 筛选出的样本较少，进一步放宽条件...")
    high_confidence_indices = []
    high_confidence_scores = []
    
    # 更宽松的条件：只要真实标签的平均预测概率≥0.5，或者至少有一个真实标签概率≥0.6
    for i in range(len(df_train)):
        true_labels = y_train[i]
        pred_proba = y_pred_proba[i]
        
        if true_labels.sum() == 0:
            continue
        
        true_label_probs = pred_proba[true_labels == 1]
        avg_prob_for_true = true_label_probs.mean()
        max_prob_for_true = true_label_probs.max()
        
        # 更宽松的条件
        if avg_prob_for_true >= 0.5 or max_prob_for_true >= 0.6:
            high_confidence_indices.append(i)
            high_confidence_scores.append({
                'index': i,
                'avg_prob_for_true': avg_prob_for_true,
                'max_prob_for_true': max_prob_for_true,
                'max_prob_overall': pred_proba.max(),
                'num_true_labels': true_labels.sum(),
                'has_true_in_top3': False
            })
    
    print(f"放宽后高置信样本数: {len(high_confidence_indices)} / {len(df_train)}")
    print(f"放宽后高置信样本比例: {len(high_confidence_indices)/len(df_train)*100:.2f}%")

# ========================
# 5. 保存结果
# ========================
print("\n" + "="*80)
print("保存结果...")
print("="*80)

# 保存高置信样本的索引和详细信息
t_clean_indices = np.array(high_confidence_indices)
t_clean_df = df_train.iloc[t_clean_indices].copy()
t_clean_df['置信度得分'] = [s['avg_prob_for_true'] for s in high_confidence_scores]
t_clean_df['最大真实标签概率'] = [s['max_prob_for_true'] for s in high_confidence_scores]
t_clean_df['最大预测概率'] = [s['max_prob_overall'] for s in high_confidence_scores]
t_clean_df['真实标签数'] = [s['num_true_labels'] for s in high_confidence_scores]

# 保存到Excel
output_file = os.path.join(OUTPUT_DIR, "T_clean_高置信样本池.xlsx")
t_clean_df.to_excel(output_file, index=False)
print(f"✓ 高置信样本池已保存至: {output_file}")
print(f"  样本数: {len(t_clean_df)}")

# 保存索引列表（用于后续代码）
index_file = os.path.join(OUTPUT_DIR, "T_clean_索引列表.txt")
with open(index_file, 'w', encoding='utf-8') as f:
    f.write(f"# 高置信样本池索引列表\n")
    f.write(f"# 总样本数: {len(df_train)}\n")
    f.write(f"# 高置信样本数: {len(t_clean_indices)}\n")
    f.write(f"# 置信度阈值: {CONFIDENCE_THRESHOLD}\n")
    f.write(f"# 最小预测概率: {MIN_PREDICTED_PROB}\n\n")
    for idx in t_clean_indices:
        f.write(f"{idx}\n")
print(f"✓ 索引列表已保存至: {index_file}")

# 保存统计信息
stats = {
    '总训练样本数': len(df_train),
    '高置信样本数': len(t_clean_indices),
    '高置信样本比例': f"{len(t_clean_indices)/len(df_train)*100:.2f}%",
    '置信度阈值': CONFIDENCE_THRESHOLD,
    '最小预测概率阈值': MIN_PREDICTED_PROB,
    '各标签在高置信样本中的分布': {
        label: int(y_train[t_clean_indices, idx].sum()) 
        for idx, label in enumerate(VOLUNTEER_TYPES)
    }
}

import json
stats_file = os.path.join(OUTPUT_DIR, "T_clean_统计信息.json")
with open(stats_file, 'w', encoding='utf-8') as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print(f"✓ 统计信息已保存至: {stats_file}")

# 打印统计信息
print("\n" + "="*80)
print("高置信样本池统计信息:")
print("="*80)
print(f"总训练样本数: {len(df_train)}")
print(f"高置信样本数: {len(t_clean_indices)} ({len(t_clean_indices)/len(df_train)*100:.2f}%)")
print(f"\n各标签在高置信样本中的分布:")
for idx, label in enumerate(VOLUNTEER_TYPES):
    count = int(y_train[t_clean_indices, idx].sum())
    total_count = int(y_train[:, idx].sum())
    if total_count > 0:
        print(f"  {label}: {count} / {total_count} ({count/total_count*100:.1f}% 保留)")
    else:
        print(f"  {label}: {count} / {total_count} (无原始样本)")

# 打印置信度分布
if len(high_confidence_scores) > 0:
    avg_probs = [s['avg_prob_for_true'] for s in high_confidence_scores]
    max_probs = [s['max_prob_for_true'] for s in high_confidence_scores]
    print(f"\n置信度统计:")
    print(f"  平均真实标签概率: {np.mean(avg_probs):.4f} (范围: {np.min(avg_probs):.4f} - {np.max(avg_probs):.4f})")
    print(f"  最大真实标签概率: {np.mean(max_probs):.4f} (范围: {np.min(max_probs):.4f} - {np.max(max_probs):.4f})")

print("\n" + "="*80)
print("✅ 高置信样本池筛选完成！")
print("="*80)