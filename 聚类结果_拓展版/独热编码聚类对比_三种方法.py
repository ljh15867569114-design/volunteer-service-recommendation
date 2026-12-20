"""
独热编码 + 聚类对比脚本
对 T_clean_高置信样本池.xlsx 中的独热编码特征进行聚类，
使用与「统一测试8个编码器聚类+k遍历」相同的三种方法（spectral / agglomerative / hdbscan）
与相同的评估指标（最佳K、轮廓系数、簇内一致性、CH指数、DB指数、Dunn指数），
用于与编码器嵌入聚类效果对比。

----------------------------
输入
----------------------------
1) T_clean_高置信样本池.xlsx（默认路径：../高置信样本池结果/T_clean_高置信样本池.xlsx）
   - 由「高置信样本池筛选代码」生成，需包含独热编码特征列（不以 target_ 开头的数值列）。
   - 脚本会自动排除：target_*、置信度得分、最大真实标签概率、最大预测概率、真实标签数。

2) train_set_T_clean_描述性语句.xlsx（默认路径：../描述性语句/train_set_T_clean_描述性语句.xlsx）
   - 与高置信样本一一对应的描述性语句，用于代表性样本的文本与 TF-IDF 关键词。
   - 行数必须与 T_clean_高置信样本池.xlsx 一致。

----------------------------
输出
----------------------------
1) 目录 results_onehot_聚类/
   - method_spectral/   spectral 聚类结果与可视化
   - method_agglomerative/   agglomerative 聚类结果与可视化
   - method_hdbscan/   HDBSCAN 聚类结果与可视化
   每个子目录下：
   - 聚类分析结果_K3（或 K4/K5/HDBSCAN）.xlsx：聚类结果、性能指标、所有K值对比、代表性样本、簇统计
   - K3/K4/K5 的 二维/三维 PCA.tiff 图（HDBSCAN 为 HDBSCAN_二维PCA.tiff 等）

2) results_onehot_聚类/独热编码_三种聚类方法_汇总.xlsx
   - 表「各方法最佳结果」：三种方法的最佳K、轮廓系数、簇内一致性、CH指数、DB指数、Dunn指数等
   - 表「Spectral_Agg_所有K值性能」：spectral/agglomerative 在 K=3,4,5 的详细指标

可与「所有编码器_所有聚类方法_汇总总表.xlsx」中的编码器结果对比，评估编码器 vs 独热编码的聚类效果。
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.feature_extraction.text import TfidfVectorizer
import hdbscan
import warnings
warnings.filterwarnings('ignore')

# 字体与可视化样式设置（与「统一测试8个编码器聚类+k遍历.py」保持一致）
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 16
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 16
plt.rcParams['ytick.labelsize'] = 16
plt.rcParams['legend.fontsize'] = 16

# 聚类可视化图专用常量（边框加粗、坐标与数字加粗加大、图例左上角紧凑、散点稍大）
VIS_SCATTER_SIZE = 100
VIS_SCATTER_LINEWIDTH = 0.9
VIS_AXIS_LABEL_SIZE = 16
VIS_TICK_LABEL_SIZE = 16
VIS_AXIS_FONT = 'Arial'  # 坐标轴标签、刻度数字统一用 Arial 加粗
VIS_LEGEND_KW = dict(
    loc='upper left',
    fontsize=16,
    prop=dict(family='Arial', weight='bold', size=16),
    handlelength=1.2,
    handletextpad=0.5,
    borderaxespad=0.8,
)
VIS_SPINE_LW = 2
VIS_TICK_WIDTH, VIS_TICK_LEN = 2, 6

# ========================
# 配置参数（可修改）
# ========================
# 高置信样本池 xlsx（含独热编码特征 + target_* 等列）
INPUT_ONEHOT_PATH = os.path.join("..", "高置信样本池结果", "T_clean_高置信样本池.xlsx")
# 高置信样本池对应的描述性语句（用于代表性样本的文本与 TF-IDF）
INPUT_TEXT_PATH = os.path.join("..", "描述性语句", "train_set_T_clean_描述性语句.xlsx")
# 结果输出根目录
OUTPUT_BASE_DIR = "./results_onehot_聚类"

K_CANDIDATES = [3, 4, 5]
MIN_INTRA_CONSISTENCY = 0.95
CLUSTERING_METHODS = ['spectral', 'agglomerative', 'hdbscan']

# 独热编码数据使用欧氏距离（与编码器脚本的余弦区分）
DISTANCE_METRIC = 'euclidean'


def compute_dunn_index(X, labels, metric='euclidean'):
    """计算 Dunn 指数（簇间最小距离 / 簇内最大距离，越大越好）"""
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    if n_clusters < 2:
        return 0.0
    max_intra = 0.0
    for label in unique_labels:
        mask = labels == label
        cluster_points = X[mask]
        if len(cluster_points) > 1:
            dists = pairwise_distances(cluster_points, metric=metric)
            max_dist = np.max(dists[dists > 0])
            max_intra = max(max_intra, max_dist)
    if max_intra == 0:
        return float('inf')
    min_inter = float('inf')
    for i, li in enumerate(unique_labels):
        for j, lj in enumerate(unique_labels):
            if i < j:
                ci = X[labels == li]
                cj = X[labels == lj]
                inter_dists = pairwise_distances(ci, cj, metric=metric)
                min_inter = min(min_inter, np.min(inter_dists))
    return min_inter / max_intra if min_inter != float('inf') else 0.0


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    input_onehot = os.path.abspath(INPUT_ONEHOT_PATH)
    input_text = os.path.abspath(INPUT_TEXT_PATH)
    output_base = os.path.abspath(OUTPUT_BASE_DIR)
    os.makedirs(output_base, exist_ok=True)

    # ========================
    # 1. 读取数据
    # ========================
    print("=" * 80)
    print("读取独热编码数据与描述性语句...")
    print("=" * 80)

    if not os.path.isfile(input_onehot):
        raise FileNotFoundError(f"未找到独热编码文件: {input_onehot}\n请将 T_clean_高置信样本池.xlsx 放在 高置信样本池结果/ 下，或修改脚本顶部 INPUT_ONEHOT_PATH。")
    if not os.path.isfile(input_text):
        raise FileNotFoundError(f"未找到描述性语句文件: {input_text}\n请将 train_set_T_clean_描述性语句.xlsx 放在 描述性语句/ 下，或修改脚本顶部 INPUT_TEXT_PATH。")

    df = pd.read_excel(input_onehot)
    df_text = pd.read_excel(input_text, header=None, names=['text'])
    sentences = df_text['text'].astype(str).tolist()

    if len(df) != len(df_text):
        raise ValueError(f"样本数不一致: 独热 {len(df)} vs 描述性语句 {len(df_text)}，请确保二者对应同一批 T_clean 样本。")

    # 特征列：非 target_ 且非高置信筛选时追加的几列
    exclude_cols = {'置信度得分', '最大真实标签概率', '最大预测概率', '真实标签数'}
    feature_columns = [c for c in df.columns if not c.startswith('target_') and c not in exclude_cols]
    if not feature_columns:
        raise ValueError("未找到特征列，请确认 xlsx 中含有独热编码特征列（且列名不以 target_ 开头）。")

    X = df[feature_columns].values.astype(np.float64)
    total_samples = X.shape[0]
    print(f"样本数: {total_samples}, 特征维度: {X.shape[1]}")
    print(f"特征列数: {len(feature_columns)}")

    # 与编码器脚本一致的 df 结构（用于后续代表性样本等）
    df = df.copy()
    df['original_index'] = np.arange(len(df))
    df['excel_row_number'] = np.arange(1, len(df) + 1)
    if 'text' not in df.columns:
        df['text'] = sentences

    all_best_results = []
    all_k_performance_results = []

    # ========================
    # 2. 三种聚类方法
    # ========================
    for method in CLUSTERING_METHODS:
        print(f"\n{'='*80}")
        print(f"聚类方法: {method.upper()}")
        print("=" * 80)

        method_output_dir = os.path.join(output_base, f"method_{method}")
        os.makedirs(method_output_dir, exist_ok=True)

        k_performance = []
        k_clustering_results = {}

        if method in ['spectral', 'agglomerative']:
            for k in K_CANDIDATES:
                print(f"  测试 K={k}...")
                if method == 'spectral':
                    # 欧氏距离 -> 相似度（RBF 或 1/(1+dist)）；此处用 precomputed 需相似度矩阵
                    dist_matrix = pairwise_distances(X, metric=DISTANCE_METRIC)
                    aff_matrix = 1.0 / (1.0 + dist_matrix)
                    clustering = SpectralClustering(n_clusters=k, affinity='precomputed', random_state=42)
                    labels = clustering.fit_predict(aff_matrix)
                else:
                    clustering = AgglomerativeClustering(n_clusters=k, metric=DISTANCE_METRIC, linkage='average')
                    labels = clustering.fit_predict(X)

                k_clustering_results[k] = labels

                sil = silhouette_score(X, labels, metric=DISTANCE_METRIC)
                intra_sim = []
                for i in range(k):
                    mask = labels == i
                    vecs = X[mask]
                    if len(vecs) > 1:
                        dists = pairwise_distances(vecs, metric=DISTANCE_METRIC)
                        mean_dist = dists.mean()
                        # 簇内一致性：1 - 平均距离/最大可能距离，与编码器脚本“1-距离”语义一致
                        max_d = np.sqrt(X.shape[1])  # 0/1 向量间最大欧氏距离
                        intra_sim.append(max(0.0, 1.0 - mean_dist / max_d) if max_d > 0 else 1.0)
                    else:
                        intra_sim.append(1.0)
                avg_intra = np.mean(intra_sim)
                ch = calinski_harabasz_score(X, labels)
                db = davies_bouldin_score(X, labels)
                dunn = compute_dunn_index(X, labels, metric=DISTANCE_METRIC)

                result = {
                    'K值': k,
                    '轮廓系数': sil,
                    '簇内一致性': avg_intra,
                    'CH指数': ch,
                    'DB指数': db,
                    'Dunn指数': dunn,
                    '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                    '簇分布': [int(np.sum(labels == i)) for i in range(k)],
                }
                k_performance.append(result)
                all_k_performance_results.append({
                    '聚类方法': '独热编码_' + method,
                    'K值': k,
                    '轮廓系数': sil,
                    '簇内一致性': avg_intra,
                    'CH指数': ch,
                    'DB指数': db,
                    'Dunn指数': dunn,
                    '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                    '簇分布': str([int(np.sum(labels == i)) for i in range(k)]),
                })
                print(f"    轮廓系数: {sil:.4f}, 簇内一致性: {avg_intra:.4f}, CH: {ch:.2f}, DB: {db:.4f}, Dunn: {dunn:.4f}")

                # 可视化 2D/3D PCA（样式与「统一测试8个编码器聚类+k遍历.py」保持一致）
                X_scaled = StandardScaler().fit_transform(X)
                for dim, name in [(2, '二维'), (3, '三维')]:
                    pca = PCA(n_components=dim)
                    X_pca = pca.fit_transform(X_scaled)
                    fig = plt.figure(figsize=(10, 8) if dim == 2 else (12, 10))
                    if dim == 2:
                        ax = fig.add_subplot(111)
                        for i in range(k):
                            mask = labels == i
                            ax.scatter(
                                X_pca[mask, 0],
                                X_pca[mask, 1],
                                label=f'Cluster {i}',
                                alpha=0.7,
                                s=VIS_SCATTER_SIZE,
                                edgecolors='black',
                                linewidths=VIS_SCATTER_LINEWIDTH,
                            )
                        ax.set_xlabel(
                            f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_ylabel(
                            f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        for spine in ax.spines.values():
                            spine.set_linewidth(VIS_SPINE_LW)
                        ax.tick_params(
                            axis='both',
                            labelsize=VIS_TICK_LABEL_SIZE,
                            width=VIS_TICK_WIDTH,
                            length=VIS_TICK_LEN,
                        )
                        for label in ax.get_xticklabels() + ax.get_yticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    else:
                        ax = fig.add_subplot(111, projection='3d')
                        for i in range(k):
                            mask = labels == i
                            ax.scatter(
                                X_pca[mask, 0],
                                X_pca[mask, 1],
                                X_pca[mask, 2],
                                label=f'Cluster {i}',
                                alpha=0.7,
                                s=VIS_SCATTER_SIZE,
                                edgecolors='black',
                                linewidths=VIS_SCATTER_LINEWIDTH,
                            )
                        ax.set_xlabel(
                            f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_ylabel(
                            f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_zlabel(
                            f'PC3 ({pca.explained_variance_ratio_[2]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.tick_params(
                            axis='both',
                            labelsize=VIS_TICK_LABEL_SIZE,
                            width=VIS_TICK_WIDTH,
                            length=VIS_TICK_LEN,
                        )
                        for label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    plt.tight_layout()
                    plt.savefig(os.path.join(method_output_dir, f'K{k}_{name}PCA.tiff'), dpi=600, format='tiff')
                    plt.close()

            k_perf_df = pd.DataFrame(k_performance)
            valid_df = k_perf_df[k_perf_df['是否满足簇内一致性≥0.95']]
            if len(valid_df) > 0:
                best_idx = valid_df['轮廓系数'].idxmax()
            else:
                best_idx = k_perf_df['轮廓系数'].idxmax()
            best_result = k_perf_df.loc[best_idx].to_dict()
            best_k = int(best_result['K值'])
            best_labels = k_clustering_results[best_k]
            noise_count = 0

        else:  # hdbscan
            print("  运行 HDBSCAN (自动确定簇数)...")
            min_cluster_size = max(3, total_samples // 15)
            clusterer = hdbscan.HDBSCAN(
                metric=DISTANCE_METRIC,
                min_cluster_size=min_cluster_size,
                min_samples=2,
                cluster_selection_method='eom',
                algorithm='best',
                core_dist_n_jobs=-1,
            )
            labels = clusterer.fit_predict(X)
            unique_labels = np.unique(labels)
            n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
            noise_count = int(np.sum(labels == -1))
            print(f"    聚成 {n_clusters} 个簇，噪声点: {noise_count} 个")

            non_noise_mask = labels != -1
            if n_clusters >= 2 and np.sum(non_noise_mask) > 1:
                sil = silhouette_score(X[non_noise_mask], labels[non_noise_mask], metric=DISTANCE_METRIC)
                ch = calinski_harabasz_score(X[non_noise_mask], labels[non_noise_mask])
                db = davies_bouldin_score(X[non_noise_mask], labels[non_noise_mask])
                dunn = compute_dunn_index(X[non_noise_mask], labels[non_noise_mask], metric=DISTANCE_METRIC)
            else:
                sil, ch, db, dunn = -1.0, -1.0, -1.0, -1.0

            avg_intra = 0.0
            if n_clusters > 0:
                intra_vals = []
                for lbl in unique_labels:
                    if lbl == -1:
                        continue
                    mask = labels == lbl
                    vecs = X[mask]
                    if len(vecs) > 1:
                        dists = pairwise_distances(vecs, metric=DISTANCE_METRIC)
                        mean_dist = dists.mean()
                        max_d = np.sqrt(X.shape[1])
                        intra_vals.append(max(0.0, 1.0 - mean_dist / max_d) if max_d > 0 else 1.0)
                    else:
                        intra_vals.append(1.0)
                avg_intra = np.mean(intra_vals) if intra_vals else 1.0

            best_k = n_clusters
            best_labels = labels
            best_result = {
                'K值': best_k,
                '轮廓系数': sil,
                '簇内一致性': avg_intra,
                'CH指数': ch,
                'DB指数': db,
                'Dunn指数': dunn,
                '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                '簇分布': [int(np.sum(labels == i)) for i in range(n_clusters)] if n_clusters > 0 else [],
                '噪声点数量': noise_count,
            }

            if n_clusters > 0:
                vis_X = StandardScaler().fit_transform(X[non_noise_mask])
                vis_labels = labels[non_noise_mask]
                for dim, name in [(2, '二维'), (3, '三维')]:
                    pca = PCA(n_components=dim)
                    X_pca = pca.fit_transform(vis_X)
                    fig = plt.figure(figsize=(10, 8) if dim == 2 else (12, 10))
                    if dim == 2:
                        ax = fig.add_subplot(111)
                        for i, cid in enumerate(sorted(np.unique(vis_labels))):
                            mask = vis_labels == cid
                            ax.scatter(
                                X_pca[mask, 0],
                                X_pca[mask, 1],
                                label=f'Cluster {cid}',
                                alpha=0.7,
                                s=VIS_SCATTER_SIZE,
                                edgecolors='black',
                                linewidths=VIS_SCATTER_LINEWIDTH,
                            )
                        ax.set_xlabel(
                            f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_ylabel(
                            f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        for spine in ax.spines.values():
                            spine.set_linewidth(VIS_SPINE_LW)
                        ax.tick_params(
                            axis='both',
                            labelsize=VIS_TICK_LABEL_SIZE,
                            width=VIS_TICK_WIDTH,
                            length=VIS_TICK_LEN,
                        )
                        for label in ax.get_xticklabels() + ax.get_yticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    else:
                        ax = fig.add_subplot(111, projection='3d')
                        for i, cid in enumerate(sorted(np.unique(vis_labels))):
                            mask = vis_labels == cid
                            ax.scatter(
                                X_pca[mask, 0],
                                X_pca[mask, 1],
                                X_pca[mask, 2],
                                label=f'Cluster {cid}',
                                alpha=0.7,
                                s=VIS_SCATTER_SIZE,
                                edgecolors='black',
                                linewidths=VIS_SCATTER_LINEWIDTH,
                            )
                        ax.set_xlabel(
                            f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_ylabel(
                            f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.set_zlabel(
                            f'PC3 ({pca.explained_variance_ratio_[2]:.1%})',
                            fontweight='bold',
                            fontsize=VIS_AXIS_LABEL_SIZE,
                            fontfamily=VIS_AXIS_FONT,
                        )
                        ax.tick_params(
                            axis='both',
                            labelsize=VIS_TICK_LABEL_SIZE,
                            width=VIS_TICK_WIDTH,
                            length=VIS_TICK_LEN,
                        )
                        for label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    plt.tight_layout()
                    plt.savefig(os.path.join(method_output_dir, f'HDBSCAN_{name}PCA.tiff'), dpi=600, format='tiff')
                    plt.close()
            else:
                with open(os.path.join(method_output_dir, "HDBSCAN_无有效簇.txt"), 'w', encoding='utf-8') as f:
                    f.write("HDBSCAN 将所有样本判为噪声点，无法生成聚类可视化。\n")

        # ========================
        # 3. 代表性样本（几何中心：欧氏距离下距簇中心最近）
        # ========================
        print(f"  提取代表性样本 (K={best_k})...")
        vectorizer = TfidfVectorizer(max_features=100, stop_words=None)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out()

        representative_data = []
        valid_labels = [lbl for lbl in np.unique(best_labels) if lbl != -1]

        for cluster_id in valid_labels:
            mask = best_labels == cluster_id
            size = np.sum(mask)
            cluster_vecs = X[mask]
            center = cluster_vecs.mean(axis=0)
            center_exp = center.reshape(1, -1)
            distances = pairwise_distances(cluster_vecs, center_exp, metric=DISTANCE_METRIC).flatten()
            rep_local_idx = np.argmin(distances)
            global_indices = np.where(mask)[0]
            rep_global_idx = global_indices[rep_local_idx]

            rep_row = df.iloc[rep_global_idx]
            excel_row = int(rep_row['excel_row_number'])
            full_text = str(rep_row['text'])

            cluster_tfidf = tfidf_matrix[mask].mean(axis=0).A1
            top_idx = np.argsort(cluster_tfidf)[-5:]
            keywords = ', '.join([feature_names[i] for i in top_idx[::-1]])

            representative_data.append({
                '簇编号': int(cluster_id),
                '簇大小': int(size),
                'Excel行号': excel_row,
                '原始索引': int(rep_global_idx),
                '代表性样本完整内容': full_text,
                '关键词': keywords,
                '距离簇中心距离（欧氏）': float(distances[rep_local_idx]),
            })

        cluster_df = df[['text', 'original_index', 'excel_row_number']].copy()
        cluster_df['cluster'] = best_labels

        output_file = os.path.join(method_output_dir, f'聚类分析结果_{"K" + str(best_k) if method != "hdbscan" else "HDBSCAN"}.xlsx')
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            cluster_df.to_excel(writer, sheet_name='聚类结果', index=False)
            pd.DataFrame([best_result]).to_excel(writer, sheet_name='性能指标', index=False)
            if method in ['spectral', 'agglomerative']:
                pd.DataFrame(k_performance).to_excel(writer, sheet_name='所有K值对比', index=False)
            pd.DataFrame(representative_data).to_excel(writer, sheet_name='代表性样本', index=False)
            stats_data = []
            for lbl in valid_labels:
                count = int(np.sum(best_labels == lbl))
                stats_data.append({'簇编号': lbl, '簇大小': count, '簇占比': f"{count / total_samples * 100:.2f}%"})
            if method == 'hdbscan' and noise_count > 0:
                stats_data.append({'簇编号': '噪声点', '簇大小': noise_count, '簇占比': f"{noise_count / total_samples * 100:.2f}%"})
            pd.DataFrame(stats_data).to_excel(writer, sheet_name='簇统计', index=False)

        all_best_results.append({
            '聚类方法': '独热编码_' + method,
            '最佳K值': best_k,
            '轮廓系数': best_result['轮廓系数'],
            '簇内一致性': best_result['簇内一致性'],
            'CH指数': best_result['CH指数'],
            'DB指数': best_result['DB指数'],
            'Dunn指数': best_result['Dunn指数'],
            '是否满足簇内一致性≥0.95': best_result['是否满足簇内一致性≥0.95'],
            '簇分布': str(best_result['簇分布']),
            '输出目录': method_output_dir,
        })
        print(f"  ✅ 结果已保存至: {method_output_dir}")

    # ========================
    # 4. 汇总表
    # ========================
    print(f"\n{'='*80}")
    print("生成汇总表...")
    print("=" * 80)

    best_summary_df = pd.DataFrame(all_best_results)
    all_k_df = pd.DataFrame(all_k_performance_results)

    summary_file = os.path.join(output_base, '独热编码_三种聚类方法_汇总.xlsx')
    with pd.ExcelWriter(summary_file, engine='openpyxl') as writer:
        best_summary_df.to_excel(writer, sheet_name='各方法最佳结果', index=False)
        all_k_df.to_excel(writer, sheet_name='Spectral_Agg_所有K值性能', index=False)

    print(f"\n✅ 汇总表已保存: {summary_file}")
    print("=" * 80)
    print("独热编码 + 三种聚类方法 完成。可与「统一测试8个编码器聚类+k遍历」的汇总表对比轮廓系数、CH、DB、Dunn 等指标。")
    print("=" * 80)


if __name__ == "__main__":
    main()
