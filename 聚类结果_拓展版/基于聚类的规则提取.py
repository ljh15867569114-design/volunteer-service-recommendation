"""
基于聚类结果的规则提取（增强版）
从语义编码器聚类结果中提取规则，更适合多标签、倾向性数据

整合功能：
1. 从描述性语句提取原始特征（借鉴编码器可解释性分析）
2. 特征重要性分析（识别关键特征）
3. 各簇在重要特征上的代表性取值
4. 各簇的志愿服务类别选择分布
5. 生成类型级规则（用于提示词模板）

使用方法：
1. 修改配置参数中的 CLUSTER_RESULT_PATH 和 EXPERIMENT_NAME
2. 运行脚本
"""

import pandas as pd
import numpy as np
import os
import json
import re
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import matplotlib
PLOT_FONT_FAMILY = 'Arial'
PLOT_FONT_SIZE = 16
PLOT_FONT_WEIGHT = 'bold'
PLOT_DPI = 600
PLOT_FORMAT = 'tiff'
PLOT_FIGSIZE = (14, 8.5)
PLOT_AXIS_LINEWIDTH = 1.5
PLOT_GRID_ALPHA = 0.30
PLOT_YTICK_PAD = 10
PLOT_LEFT_MARGIN = 0.34
PLOT_RIGHT_MARGIN = 0.97
PLOT_TOP_MARGIN = 0.92
PLOT_BOTTOM_MARGIN = 0.10

matplotlib.rcParams['font.family'] = PLOT_FONT_FAMILY
matplotlib.rcParams['font.sans-serif'] = [PLOT_FONT_FAMILY]
matplotlib.rcParams['axes.unicode_minus'] = False
# Publication-ready plotting configuration
matplotlib.rcParams['font.size'] = PLOT_FONT_SIZE
matplotlib.rcParams['font.weight'] = PLOT_FONT_WEIGHT
matplotlib.rcParams['axes.titleweight'] = PLOT_FONT_WEIGHT
matplotlib.rcParams['axes.labelweight'] = PLOT_FONT_WEIGHT
matplotlib.rcParams['axes.titlesize'] = PLOT_FONT_SIZE
matplotlib.rcParams['axes.labelsize'] = PLOT_FONT_SIZE
matplotlib.rcParams['xtick.labelsize'] = PLOT_FONT_SIZE
matplotlib.rcParams['ytick.labelsize'] = PLOT_FONT_SIZE
matplotlib.rcParams['figure.dpi'] = 300
matplotlib.rcParams['savefig.dpi'] = PLOT_DPI
matplotlib.rcParams['savefig.format'] = PLOT_FORMAT

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ========================
# 配置参数（每次运行前修改这里）
# ========================
# 方案1: moka-ai/m3e-large + agglomerative (K=3)
# CLUSTER_RESULT_PATH = "results_best_k_moka-ai_m3e-large/method_agglomerative/聚类分析结果_K3.xlsx"
# EXPERIMENT_NAME = "m3e-large_agglomerative_K3"

# 方案2: moka-ai/m3e-large + hdbscan (K=2)
# CLUSTER_RESULT_PATH = "results_best_k_moka-ai_m3e-large/method_hdbscan/聚类分析结果_HDBSCAN.xlsx"
# EXPERIMENT_NAME = "m3e-large_hdbscan_K2"

# 方案3: thenlper/gte-large-zh + hdbscan（6簇，示例数量与簇数一致）
CLUSTER_RESULT_PATH = "results_best_k_thenlper_gte-large-zh/method_hdbscan/聚类分析结果_HDBSCAN.xlsx"
EXPERIMENT_NAME = "gte-large-zh_hdbscan_6簇"

# 高置信样本池的独热编码数据（用于获取标签）
T_CLEAN_DATA_PATH = "T_clean_高置信样本池.xlsx"

# 高置信样本池的描述性语句（用于匹配聚类结果和提取特征）
T_CLEAN_TEXT_PATH = "train_set_T_clean_描述性语句.xlsx"

# 输出目录（会根据实验名称自动创建子目录）
OUTPUT_BASE_DIR = "领域规则挖掘/领域规则挖掘结果/基于聚类/"

# 7个志愿类型
VOLUNTEER_TYPES = [
    "社区服务",
    "教育支持", 
    "环境保护",
    "健康与医疗",
    "急救援助",
    "文化与艺术",
    "体育赛事"
]

# 定义原始特征列（用于从描述性语句提取特征）
FEATURE_COLUMNS = [
    '年级',
    '专业',
    '政治面貌',
    '空余时间',
    '近两年参与志愿服务次数',
    '兴趣爱好',
    '过往参与志愿服务感受',
    '未来参与志愿服务意愿',
    '你认为你对志愿服务了解吗',
    '最希望得到的回报',
    '外界影响',
    '最不想参与的志愿服务类型'
]

# 图和导出表中使用的英文特征名
FEATURE_LABEL_MAP = {
    '年级': 'Grade',
    '专业': 'Major',
    '政治面貌': 'Political Status',
    '空余时间': 'Available Time',
    '近两年参与志愿服务次数': 'Volunteer Experience',
    '兴趣爱好': 'Interests',
    '过往参与志愿服务感受': 'Past Volunteer Experience Evaluation',
    '未来参与志愿服务意愿': 'Willingness to Participate',
    '你认为你对志愿服务了解吗': 'Awareness of Volunteer Services',
    '最希望得到的回报': 'Expected Rewards',
    '外界影响': 'External Influence',
    '最不想参与的志愿服务类型': 'Least Preferred Service Types',
}

# 规则阈值
MIN_CLUSTER_SIZE = 10  # 簇的最小样本数
MIN_TYPE_RATIO = 0.5   # 某个类型在簇中的最小比例（50%以上才认为是该簇的主要类型）
MIN_TYPE_RATIO_FOR_RULE = 0.3  # 生成类型级规则时的最小比例阈值（30%以上就纳入规则）
CUMULATIVE_IMPORTANCE_THRESHOLD = 0.8  # 累计重要性达到该比例的前几个特征用于规则与代表性取值（如 80%）
# 各簇在前五个特征上的代表性取值：前5个特征用较低阈值以保证都有代表值，其余特征仍用 REP_VALUE_RATIO_OTHER
REP_VALUE_RATIO_TOP5 = 0.15   # 前5个特征的最小占比阈值（15%即可作为代表值）
REP_VALUE_RATIO_OTHER = 0.3   # 其余重要特征的最小占比阈值（30%）

os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, EXPERIMENT_NAME)


def format_feature_label(feature_name):
    return FEATURE_LABEL_MAP.get(feature_name, str(feature_name))


def style_sci_axis(ax):
    ax.tick_params(axis='both', labelsize=PLOT_FONT_SIZE, width=PLOT_AXIS_LINEWIDTH, length=5)
    ax.tick_params(axis='y', pad=PLOT_YTICK_PAD)
    for spine in ax.spines.values():
        spine.set_linewidth(PLOT_AXIS_LINEWIDTH)
    for label in ax.get_xticklabels():
        label.set_fontname(PLOT_FONT_FAMILY)
        label.set_fontweight(PLOT_FONT_WEIGHT)
        label.set_fontsize(PLOT_FONT_SIZE)
    for label in ax.get_yticklabels():
        label.set_fontname(PLOT_FONT_FAMILY)
        label.set_fontweight(PLOT_FONT_WEIGHT)
        label.set_fontsize(PLOT_FONT_SIZE)
        label.set_horizontalalignment('right')
        label.set_multialignment('left')
    ax.grid(axis='x', linestyle='--', linewidth=0.8, alpha=PLOT_GRID_ALPHA)
    ax.set_axisbelow(True)


def finalize_sci_figure(fig):
    fig.subplots_adjust(
        left=PLOT_LEFT_MARGIN,
        right=PLOT_RIGHT_MARGIN,
        top=PLOT_TOP_MARGIN,
        bottom=PLOT_BOTTOM_MARGIN,
    )
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========================
# 辅助函数：从描述性语句提取原始特征（借鉴编码器可解释性分析）
# ========================
def extract_features_from_text(text):
    """
    从描述性语句中提取原始特征值
    
    描述性语句格式示例：
    "年级：大二，专业：理工科类，政治面貌：群众，兴趣爱好：社区服务、户外活动，..."
    
    返回：
    dict: {特征名: 特征值}
    """
    if pd.isna(text):
        return {col: None for col in FEATURE_COLUMNS}
    
    text_str = str(text)
    features = {}
    
    # 1. 年级
    match = re.search(r'年级：([^，。；\n]+)', text_str)
    features['年级'] = match.group(1).strip() if match else None
    
    # 2. 专业
    match = re.search(r'专业：([^，。；\n]+)', text_str)
    features['专业'] = match.group(1).strip() if match else None
    
    # 3. 政治面貌
    match = re.search(r'政治面貌：([^，。；\n]+)', text_str)
    features['政治面貌'] = match.group(1).strip() if match else None
    
    # 4. 空余时间
    match = re.search(r'空余时间：([^，。；\n]+)', text_str)
    features['空余时间'] = match.group(1).strip() if match else None
    
    # 5. 近两年参与志愿服务次数
    match = re.search(r'近两年参与志愿服务次数：([^，。；\n]+)', text_str)
    features['近两年参与志愿服务次数'] = match.group(1).strip() if match else None
    
    # 6. 兴趣爱好
    match = re.search(r'兴趣爱好：([^，。；\n]+)', text_str)
    features['兴趣爱好'] = match.group(1).strip() if match else None
    
    # 7. 过往参与志愿服务感受
    match = re.search(r'过往参与志愿服务感受：([^，。；\n]+)', text_str)
    features['过往参与志愿服务感受'] = match.group(1).strip() if match else None
    
    # 8. 未来参与志愿服务的意愿
    match = re.search(r'未来参与志愿服务的意愿：([^，。；\n]+)', text_str)
    features['未来参与志愿服务意愿'] = match.group(1).strip() if match else None
    
    # 9. 你认为你对志愿服务了解吗
    match = re.search(r'你认为你对志愿服务了解吗[：:]([^，。；\n]+)', text_str)
    if not match:
        match = re.search(r'对志愿服务的了解程度：([^，。；\n]+)', text_str)
    features['你认为你对志愿服务了解吗'] = match.group(1).strip() if match else None
    
    # 10. 最希望得到的回报
    match = re.search(r'最希望得到的回报是[：:]([^，。；\n]+)', text_str)
    if not match:
        match = re.search(r'最希望得到的回报[：:]([^，。；\n]+)', text_str)
    features['最希望得到的回报'] = match.group(1).strip() if match else None
    
    # 11. 外界影响
    match = re.search(r'外界[\(（]比如家人、学校、同学、组织[\)）]对你参与志愿服务产生了什么影响[：:]([^，。；\n]+)', text_str)
    if not match:
        match = re.search(r'受到外界的影响为：([^，。；\n]+)', text_str)
    features['外界影响'] = match.group(1).strip() if match else None
    
    # 12. 最不想参与的志愿服务类型
    match = re.search(r'最不想参与的志愿服务(?:有|类型为)?[：:]([^，。；\n]+)', text_str)
    features['最不想参与的志愿服务类型'] = match.group(1).strip() if match else None
    
    return features

def normalize_text(text):
    """标准化文本，用于匹配"""
    if pd.isna(text):
        return ""
    text_str = str(text).strip()
    text_str = re.sub(r'\s+', ' ', text_str)
    return text_str

# ========================
# 1. 读取聚类结果
# ========================
print("="*80)
print(f"实验方案: {EXPERIMENT_NAME}")
print("="*80)
print("\n读取聚类结果...")

try:
    cluster_df = pd.read_excel(CLUSTER_RESULT_PATH, sheet_name='聚类结果')
    print(f"✓ 聚类结果加载成功")
    print(f"  总样本数: {len(cluster_df)}")
    print(f"  列名: {list(cluster_df.columns)}")
except Exception as e:
    print(f"❌ 读取聚类结果失败: {e}")
    print(f"   请检查文件路径: {CLUSTER_RESULT_PATH}")
    exit(1)

# 获取簇标签列
cluster_col = None
for col in ['cluster', '簇编号', 'cluster_label']:
    if col in cluster_df.columns:
        cluster_col = col
        break

if cluster_col is None:
    print("❌ 未找到簇标签列，请检查聚类结果文件")
    print(f"   可用列: {list(cluster_df.columns)}")
    exit(1)

# 获取文本列
text_col = None
for col in ['text', '描述性语句', '文本']:
    if col in cluster_df.columns:
        text_col = col
        break

if text_col is None:
    print("❌ 未找到文本列，请检查聚类结果文件")
    exit(1)

clusters = cluster_df[cluster_col].values
texts = cluster_df[text_col].values

# 排除噪声点
unique_clusters = sorted([c for c in np.unique(clusters) if c != -1])
noise_count = np.sum(clusters == -1) if -1 in clusters else 0

print(f"  簇数: {len(unique_clusters)}")
print(f"  簇标签: {unique_clusters}")
if noise_count > 0:
    print(f"  噪声点: {noise_count} 个（将被忽略）")

# ========================
# 2. 读取高置信样本池数据
# ========================
print("\n" + "="*80)
print("读取高置信样本池数据...")
print("="*80)

try:
    t_clean_df = pd.read_excel(T_CLEAN_DATA_PATH)
    t_clean_texts_df = pd.read_excel(T_CLEAN_TEXT_PATH, header=None, names=['text'])
    
    print(f"✓ 高置信样本池加载成功")
    print(f"  样本数: {len(t_clean_df)}")
    
    # 获取标签列
    label_columns = [f"target_{vt}" for vt in VOLUNTEER_TYPES 
                     if f"target_{vt}" in t_clean_df.columns]
    print(f"  标签列数: {len(label_columns)}")
    
except Exception as e:
    print(f"❌ 读取高置信样本池失败: {e}")
    exit(1)

# ========================
# 3. 匹配聚类结果和高置信样本池
# ========================
print("\n" + "="*80)
print("匹配聚类结果和高置信样本池...")
print("="*80)

# 建立文本到簇标签的映射
text_to_cluster = {}
for idx, text in enumerate(texts):
    text_norm = normalize_text(text)
    if text_norm:
        text_to_cluster[text_norm] = clusters[idx]

print(f"  聚类结果中的文本数: {len(text_to_cluster)}")

# 为高置信样本池添加簇标签
t_clean_df['cluster'] = -1
matched_count = 0

for idx, row in t_clean_texts_df.iterrows():
    text_norm = normalize_text(row['text'])
    if text_norm in text_to_cluster:
        t_clean_df.loc[idx, 'cluster'] = text_to_cluster[text_norm]
        matched_count += 1

print(f"✓ 匹配成功: {matched_count} / {len(t_clean_df)} 个样本 ({matched_count/len(t_clean_df)*100:.1f}%)")

if matched_count < len(t_clean_df) * 0.8:
    print(f"⚠️ 警告：匹配率较低，可能影响规则提取准确性")

# ========================
# 4. 从描述性语句提取原始特征（借鉴编码器可解释性分析）
# ========================
print("\n" + "="*80)
print("从描述性语句提取原始特征...")
print("="*80)

# 为匹配的样本提取特征
feature_data = []
for idx, row in t_clean_texts_df.iterrows():
    if t_clean_df.loc[idx, 'cluster'] != -1:  # 只处理匹配的样本
        features = extract_features_from_text(row['text'])
        feature_data.append(features)
    else:
        feature_data.append({col: None for col in FEATURE_COLUMNS})

features_df = pd.DataFrame(feature_data)
print(f"✓ 特征提取完成: {len(FEATURE_COLUMNS)} 个特征")

# ========================
# 5. 特征重要性分析（借鉴编码器可解释性分析）
# ========================
print("\n" + "="*80)
print("特征重要性分析（识别关键特征）...")
print("="*80)

# 准备特征矩阵（只使用匹配的样本）
matched_mask = t_clean_df['cluster'] != -1
matched_clusters = t_clean_df.loc[matched_mask, 'cluster'].values
matched_features_df = features_df.loc[matched_mask].copy()

# 对特征进行编码
feature_matrix_list = []
label_encoders = {}

for col in FEATURE_COLUMNS:
    if col in matched_features_df.columns:
        values = matched_features_df[col].fillna('缺失').astype(str)
        
        # 使用LabelEncoder编码
        if col not in label_encoders:
            le = LabelEncoder()
            le.fit(values.unique())
            label_encoders[col] = le
        
        encoded = label_encoders[col].transform(values)
        feature_matrix_list.append(encoded)
    else:
        feature_matrix_list.append(np.zeros(len(matched_features_df), dtype=int))

X_features = np.column_stack(feature_matrix_list)

# 训练随机森林分类器
X_train, X_test, y_train, y_test = train_test_split(
    X_features, matched_clusters, test_size=0.3, random_state=42, stratify=matched_clusters
)

clf_features = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    # Use a single worker to avoid Windows sandbox permission issues.
    n_jobs=1
)
clf_features.fit(X_train, y_train)

# 计算特征重要性
global_feature_importance = clf_features.feature_importances_
feature_importance_df = pd.DataFrame({
    '特征': FEATURE_COLUMNS,
    '特征重要性': global_feature_importance
}).sort_values('特征重要性', ascending=False).reset_index(drop=True)
# 归一化与累计重要性（按重要性降序后逐行累加，便于判断“累计>=80%”的前几个特征）
imp_rf_raw = feature_importance_df['特征重要性'].values
imp_rf_sum = imp_rf_raw.sum()
feature_importance_df['归一化重要性(占比)'] = (imp_rf_raw / imp_rf_sum) if imp_rf_sum > 0 else 0.0
feature_importance_df['累计重要性'] = np.cumsum(feature_importance_df['归一化重要性(占比)'].values)

print(f"✓ 特征重要性计算完成")

# 保存特征重要性（含归一化、累计）
feature_importance_file = os.path.join(OUTPUT_DIR, "特征重要性.xlsx")
feature_importance_export_df = feature_importance_df.copy()
feature_importance_export_df.insert(1, 'Feature Label', feature_importance_export_df['特征'].map(format_feature_label))
feature_importance_export_df.to_excel(feature_importance_file, index=False)
print(f"✓ 特征重要性已保存: {feature_importance_file}")

# 按累计重要性>=80% 确定用于规则与代表性取值的前 k 个特征
imp_rf = feature_importance_df['特征重要性'].values
imp_norm = imp_rf / imp_rf.sum()
cumsum_rf = np.cumsum(imp_norm)
k_rf = int(np.searchsorted(cumsum_rf, CUMULATIVE_IMPORTANCE_THRESHOLD)) + 1
k_rf = min(k_rf, len(FEATURE_COLUMNS))
top_features = feature_importance_df['特征'].iloc[:k_rf].tolist()
cumulative_at_k = cumsum_rf[k_rf - 1]
print(f"\n累计重要性>={CUMULATIVE_IMPORTANCE_THRESHOLD:.0%} 的前 {k_rf} 个特征（随机森林）: {top_features}")
print(f"  累计重要性: {cumulative_at_k:.2%}")

# ========================
# 5.2 文本片段遮挡实验（各原始特征重要性）
# ========================
print("\n" + "="*80)
print("文本片段遮挡实验（计算各原始特征重要性）...")
print("="*80)

# 在测试集上计算基线准确率
baseline_acc = clf_features.score(X_test, y_test)
print(f"  基线准确率（测试集）: {baseline_acc:.4f}")

# 获取每个特征“缺失”的编码（与训练时 fillna('缺失') 一致）
missing_encoded = {}
for col in FEATURE_COLUMNS:
    le = label_encoders[col]
    if '缺失' in le.classes_:
        missing_encoded[col] = le.transform(['缺失'])[0]
    else:
        missing_encoded[col] = le.transform([le.classes_[0]])[0]  # 退化为第一个类别

# 逐个遮挡特征，计算准确率下降
mask_importance_list = []
for j, col in enumerate(FEATURE_COLUMNS):
    X_test_masked = X_test.copy()
    X_test_masked[:, j] = missing_encoded[col]
    acc_masked = clf_features.score(X_test_masked, y_test)
    drop = baseline_acc - acc_masked
    mask_importance_list.append({'特征': col, '重要性': max(0.0, drop)})

mask_importance_df = pd.DataFrame(mask_importance_list)
mask_importance_df_save = mask_importance_df.sort_values('重要性', ascending=False).reset_index(drop=True)
mask_imp = mask_importance_df_save['重要性'].values
mask_sum = mask_imp.sum()
mask_importance_df_save['归一化重要性(占比)'] = (mask_imp / mask_sum) if mask_sum > 0 else 0.0
mask_importance_df_save['累计重要性'] = np.cumsum(mask_importance_df_save['归一化重要性(占比)'].values)
mask_importance_df_save = mask_importance_df_save[['特征', '重要性', '归一化重要性(占比)', '累计重要性']]
mask_importance_file = os.path.join(OUTPUT_DIR, "文本片段遮挡_特征重要性.xlsx")
mask_importance_export_df = mask_importance_df_save.copy()
mask_importance_export_df.insert(1, 'Feature Label', mask_importance_export_df['特征'].map(format_feature_label))
mask_importance_export_df.to_excel(mask_importance_file, index=False)
print(f"✓ 文本片段遮挡实验完成，已保存: {mask_importance_file}")

# 用于条形图（升序）
mask_importance_df = mask_importance_df.sort_values('重要性', ascending=True)

# ========================
# 5.3 特征重要性可视化（随机森林 + 文本片段遮挡）
# ========================
print("\n" + "="*80)
print("生成特征重要性可视化图...")
print("="*80)

rf_plot_df = feature_importance_df.sort_values('特征重要性', ascending=True).copy()
rf_plot_df['Feature Label'] = rf_plot_df['特征'].map(format_feature_label)
fig1, ax1 = plt.subplots(figsize=PLOT_FIGSIZE)
ax1.barh(
    rf_plot_df['Feature Label'],
    rf_plot_df['特征重要性'],
    color='steelblue',
    alpha=0.88,
    edgecolor='black',
    linewidth=0.8,
)
ax1.set_xlabel('Feature Importance', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax1.set_ylabel('Feature', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax1.set_title('Random Forest Feature Importance', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax1.set_xlim(0, None)
style_sci_axis(ax1)
finalize_sci_figure(fig1)
rf_fig_path = os.path.join(OUTPUT_DIR, "random_forest_feature_importance.tiff")
plt.savefig(rf_fig_path, dpi=PLOT_DPI, format=PLOT_FORMAT, bbox_inches='tight')
plt.close()
print(f"Feature-importance figure saved: {rf_fig_path}")

mask_plot_df = mask_importance_df.copy()
mask_plot_df['Feature Label'] = mask_plot_df['特征'].map(format_feature_label)
fig2, ax2 = plt.subplots(figsize=PLOT_FIGSIZE)
ax2.barh(
    mask_plot_df['Feature Label'],
    mask_plot_df['重要性'],
    color='coral',
    alpha=0.88,
    edgecolor='black',
    linewidth=0.8,
)
ax2.set_xlabel('Importance (Accuracy Drop)', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax2.set_ylabel('Feature', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax2.set_title('Feature Importance from Text Masking', fontsize=PLOT_FONT_SIZE, fontweight=PLOT_FONT_WEIGHT, fontname=PLOT_FONT_FAMILY)
ax2.set_xlim(0, None)
style_sci_axis(ax2)
finalize_sci_figure(fig2)
mask_fig_path = os.path.join(OUTPUT_DIR, "text_masking_feature_importance.tiff")
plt.savefig(mask_fig_path, dpi=PLOT_DPI, format=PLOT_FORMAT, bbox_inches='tight')
plt.close()
print(f"Text-masking figure saved: {mask_fig_path}")

# ========================
# 6. 为每个簇提取规则（基于重要特征和标签分布）
# ========================
print("\n" + "="*80)
print("为每个簇提取规则...")
print("="*80)

cluster_rules = {}

for cluster_id in unique_clusters:
    print(f"\n--- 簇 {cluster_id} ---")
    
    # 获取该簇的样本
    cluster_mask = (t_clean_df['cluster'] == cluster_id)
    cluster_samples = t_clean_df[cluster_mask]
    cluster_features = features_df[cluster_mask]
    cluster_size = len(cluster_samples)
    
    print(f"  簇大小: {cluster_size}")
    
    if cluster_size < MIN_CLUSTER_SIZE:
        print(f"  ⚠️ 簇大小 < {MIN_CLUSTER_SIZE}，跳过")
        continue
    
    # 统计各志愿类型的选择比例
    type_ratios = {}
    for label_col in label_columns:
        type_name = label_col.replace('target_', '')
        positive_count = cluster_samples[label_col].sum()
        ratio = positive_count / cluster_size if cluster_size > 0 else 0
        type_ratios[type_name] = {
            'count': int(positive_count),
            'ratio': ratio
        }
    
    # 找出主要类型（比例 >= MIN_TYPE_RATIO）
    main_types = [(name, info) for name, info in type_ratios.items() 
                  if info['ratio'] >= MIN_TYPE_RATIO]
    main_types.sort(key=lambda x: x[1]['ratio'], reverse=True)
    
    print(f"  主要志愿类型:")
    for type_name, info in main_types:
        print(f"    {type_name}: {info['ratio']:.1%} ({info['count']}/{cluster_size})")
    
    # 统计重要特征的代表性取值（借鉴编码器可解释性分析）
    # 前5个特征用较低阈值 REP_VALUE_RATIO_TOP5，使前五个特征都有代表值；其余用 REP_VALUE_RATIO_OTHER
    feature_stats = {}
    
    for i, feature_name in enumerate(top_features):
        if feature_name not in cluster_features.columns:
            continue
        
        feature_values = cluster_features[feature_name].fillna('缺失').astype(str)
        
        if len(feature_values) > 0:
            # 统计频数，获取频数最高的值
            value_counts = feature_values.value_counts()
            if len(value_counts) > 0:
                most_frequent_value = value_counts.index[0]
                most_frequent_count = value_counts.iloc[0]
                total_count = len(feature_values)
                percentage = (most_frequent_count / total_count)
                
                # 前5个特征用较低阈值，其余保持原逻辑
                threshold = REP_VALUE_RATIO_TOP5 if i < 5 else REP_VALUE_RATIO_OTHER
                if percentage >= threshold:
                    feature_stats[feature_name] = {
                        'value': most_frequent_value,
                        'count': most_frequent_count,
                        'total': total_count,
                        'ratio': percentage
                    }
    
    # 生成规则描述
    rule_parts = []
    
    if main_types:
        main_type_names = [name for name, _ in main_types]
        if len(main_type_names) == 1:
            rule_parts.append(f"主要选择{main_type_names[0]}（{main_types[0][1]['ratio']:.0%}）")
        else:
            type_desc = "、".join(main_type_names[:2])
            rule_parts.append(f"主要选择{type_desc}等")
    
    # 添加重要特征的代表性取值
    for feature_name in top_features:
        if feature_name in feature_stats:
            stat = feature_stats[feature_name]
            if stat['value'] != '缺失':
                rule_parts.append(f"{feature_name}多为{stat['value']}（{stat['ratio']:.0%}）")
    
    cluster_rules[cluster_id] = {
        'size': cluster_size,
        'main_types': main_types,
        'type_ratios': type_ratios,
        'feature_stats': feature_stats,
        'rule_description': "；".join(rule_parts) if rule_parts else "无明显特征"
    }
    
    print(f"  规则描述: {cluster_rules[cluster_id]['rule_description']}")

# ========================
# 7. 生成提示词模板用的规则（类型级规则）
# ========================
print("\n" + "="*80)
print("生成提示词模板用的规则（类型级规则）...")
print("="*80)

# 为每个志愿类型生成规则（基于所有簇的统计）
type_rules = {}

for type_name in VOLUNTEER_TYPES:
    type_rule_parts = []
    
    # 找出该类型比例最高的簇
    relevant_clusters = []
    for cluster_id, rule_info in cluster_rules.items():
        if type_name in rule_info['type_ratios']:
            ratio = rule_info['type_ratios'][type_name]['ratio']
            if ratio >= MIN_TYPE_RATIO_FOR_RULE:  # 至少30%选择该类型
                relevant_clusters.append((cluster_id, ratio, rule_info))
    
    if relevant_clusters:
        # 按比例排序
        relevant_clusters.sort(key=lambda x: x[1], reverse=True)
        
        # 取比例最高的簇的特征
        best_cluster_id, best_ratio, best_rule = relevant_clusters[0]
        
        rule_text = f"在典型特征组合下（"
        feature_desc = []
        
        # 优先使用重要特征
        for feature_name in top_features:
            if feature_name in best_rule['feature_stats']:
                stat = best_rule['feature_stats'][feature_name]
                if stat['value'] != '缺失' and stat['ratio'] >= 0.5:  # 只有占比>=50%才写
                    feature_desc.append(f"{feature_name}为{stat['value']}")
        
        if feature_desc:
            rule_text += "，".join(feature_desc[:3]) + f"），约{best_ratio:.0%}的相似用户选择{type_name}"
        else:
            rule_text = f"约{best_ratio:.0%}的相似用户选择{type_name}"
        
        type_rule_parts.append(rule_text)
        
        # 如果有多个簇都对该类型有较高比例，可以添加第二个规则
        if len(relevant_clusters) > 1:
            second_cluster_id, second_ratio, second_rule = relevant_clusters[1]
            if second_ratio >= 0.4:  # 第二高的簇也要有40%以上
                second_desc = []
                for feature_name in top_features:
                    if feature_name in second_rule['feature_stats']:
                        stat = second_rule['feature_stats'][feature_name]
                        if stat['value'] != '缺失' and stat['ratio'] >= 0.5:
                            second_desc.append(f"{feature_name}为{stat['value']}")
                if second_desc:
                    type_rule_parts.append(f"或{''.join(second_desc[:2])}时，约{second_ratio:.0%}选择{type_name}")
    
    if type_rule_parts:
        type_rules[type_name] = "；".join(type_rule_parts)
    else:
        type_rules[type_name] = "无明显规律（需根据用户特征综合判断）"

# ========================
# 8. 保存结果
# ========================
print("\n" + "="*80)
print("保存结果...")
print("="*80)

# 保存簇级规则（Excel）
cluster_rules_data = []
for cluster_id, rule_info in cluster_rules.items():
    main_types_str = "、".join([f"{name}({info['ratio']:.0%})" 
                                for name, info in rule_info['main_types']])
    if not main_types_str:
        main_types_str = "无明显主要类型"
    
    cluster_rules_data.append({
        '簇编号': cluster_id,
        '簇大小': rule_info['size'],
        '主要志愿类型': main_types_str,
        '规则描述': rule_info['rule_description']
    })

cluster_rules_df = pd.DataFrame(cluster_rules_data)
cluster_rules_file = os.path.join(OUTPUT_DIR, "簇级规则.xlsx")
cluster_rules_df.to_excel(cluster_rules_file, index=False)
print(f"✓ 簇级规则已保存: {cluster_rules_file}")

# 保存类型级规则（用于提示词模板）
type_rules_file = os.path.join(OUTPUT_DIR, "类型级规则_提示词模板.txt")
with open(type_rules_file, 'w', encoding='utf-8') as f:
    f.write("【核心匹配规则】（基于聚类结果统计）\n\n")
    for type_name, rule_text in type_rules.items():
        f.write(f"- {type_name}：{rule_text}\n")
    f.write("\n注意：以上规则基于高置信样本的聚类结果统计得出，反映典型特征组合下的选择倾向。")
    f.write("适用于多数情况，但若用户明确表达与规则冲突的意愿，请优先尊重用户意愿。\n")

print(f"✓ 类型级规则已保存: {type_rules_file}")

# 保存详细统计（JSON）
detailed_stats = {
    'experiment_name': EXPERIMENT_NAME,
    'cluster_result_path': CLUSTER_RESULT_PATH,
    'total_samples': len(t_clean_df),
    'matched_samples': matched_count,
    'top_features': top_features,
    'clusters': {}
}
for cluster_id, rule_info in cluster_rules.items():
    detailed_stats['clusters'][f'簇{cluster_id}'] = {
        'size': rule_info['size'],
        'main_types': {name: {'count': info['count'], 'ratio': float(info['ratio'])} 
                      for name, info in rule_info['main_types']},
        'type_ratios': {name: {'count': info['count'], 'ratio': float(info['ratio'])} 
                        for name, info in rule_info['type_ratios'].items()},
        'feature_stats': {
            feat: {
                'value': stat['value'],
                'ratio': float(stat['ratio'])
            } for feat, stat in rule_info['feature_stats'].items()
        }
    }

stats_file = os.path.join(OUTPUT_DIR, "详细统计.json")
with open(stats_file, 'w', encoding='utf-8') as f:
    json.dump(detailed_stats, f, ensure_ascii=False, indent=2)
print(f"✓ 详细统计已保存: {stats_file}")

# 保存各簇在重要特征上的代表性取值（Excel）：对“累计重要性>=80%”的每个特征、每个簇都输出一行，无则填 "-"
representative_values_data = []
for cluster_id in unique_clusters:
    rule_info = cluster_rules.get(cluster_id, {})
    feature_stats = rule_info.get('feature_stats', {})
    for feature_name in top_features:
        if feature_name in feature_stats:
            stat = feature_stats[feature_name]
            representative_values_data.append({
                '簇编号': cluster_id,
                '特征': feature_name,
                '代表性取值': stat['value'],
                '频数': stat['count'],
                '总样本数': stat['total'],
                '占比': f"{stat['ratio']:.1%}"
            })
        else:
            representative_values_data.append({
                '簇编号': cluster_id,
                '特征': feature_name,
                '代表性取值': '-',
                '频数': '-',
                '总样本数': '-',
                '占比': '-'
            })

if representative_values_data:
    representative_values_df = pd.DataFrame(representative_values_data)
    # 透视表：特征为行，各簇取值为列，再追加各簇占比列
    pivot_df = representative_values_df.pivot_table(
        index='特征',
        columns='簇编号',
        values='代表性取值',
        aggfunc='first'
    ).reset_index()
    pivot_df.columns.name = None
    # 占比列（同顺序）
    ratio_df = representative_values_df.pivot_table(
        index='特征',
        columns='簇编号',
        values='占比',
        aggfunc='first'
    )
    for cid in unique_clusters:
        if cid in ratio_df.columns:
            pivot_df[f'簇{cid}_占比'] = pivot_df['特征'].map(ratio_df[cid].to_dict()).fillna('-')
    # 按特征重要性排序（与 top_features 顺序一致）
    order = {f: i for i, f in enumerate(top_features)}
    pivot_df['_order'] = pivot_df['特征'].map(order)
    pivot_df = pivot_df.sort_values('_order').drop(columns=['_order'])
    representative_file = os.path.join(OUTPUT_DIR, "各簇重要特征代表性取值.xlsx")
    pivot_df.to_excel(representative_file, index=False)
    print(f"✓ 各簇重要特征代表性取值已保存: {representative_file}（共 {len(top_features)} 个特征 × {len(unique_clusters)} 个簇）")

# 打印预览
print("\n" + "="*80)
print("提示词规则预览:")
print("="*80)
for type_name, rule_text in type_rules.items():
    print(f"\n{type_name}:")
    print(f"  {rule_text}")

print("\n" + "="*80)
print("✅ 基于聚类的规则提取完成！")
print("="*80)
print(f"\n规则统计:")
print(f"  分析簇数: {len(cluster_rules)}")
print(f"  生成规则类型数: {len([r for r in type_rules.values() if '无明显规律' not in r])}")
print(f"  使用的重要特征数: {len(top_features)}")
print(f"\n输出目录: {OUTPUT_DIR}")
