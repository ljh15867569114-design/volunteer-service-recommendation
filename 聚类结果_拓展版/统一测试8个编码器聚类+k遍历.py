import os
import numpy as np
import pandas as pd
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

# 新增 HDBSCAN
import hdbscan

# 使用 Sentence-BERT
from sentence_transformers import SentenceTransformer

import warnings
warnings.filterwarnings('ignore')

# 聚类可视化图统一采用 SCI 风格：全英文、Arial、加粗、高分辨率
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
VIS_LEGEND_KW = dict(loc='upper left', fontsize=16, prop=dict(family='Arial', weight='bold', size=16),
                     handlelength=1.2, handletextpad=0.5, borderaxespad=0.8)
VIS_SPINE_LW = 2
VIS_TICK_WIDTH, VIS_TICK_LEN = 2, 6

# ========================
# 配置参数
# ========================
MODEL_NAMES = [
    'BAAI/bge-large-zh-v1.5',
    'BAAI/bge-base-zh-v1.5',
    'thenlper/gte-large-zh',
    'moka-ai/m3e-large',
    'shibing624/text2vec-base-chinese',
    'intfloat/multilingual-e5-large',
]

K_CANDIDATES = [3, 4, 5]
MIN_INTRA_CONSISTENCY = 0.95

USE_NORMALIZE = {
    'BAAI/bge-large-zh-v1.5': True,
    'thenlper/gte-large-zh': True,
    'intfloat/multilingual-e5-large': True,
}

# 聚类方法列表
CLUSTERING_METHODS = ['spectral', 'agglomerative', 'hdbscan']

# 存储所有结果（用于最终总表）
all_best_results = []  # 每个(模型,方法)的最佳结果
all_k_performance_results = []  # 所有K值性能（仅Spectral/Agglomerative）

# ========================
# 工具函数：计算Dunn Index
# ========================
def compute_dunn_index(X, labels, metric='cosine'):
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

# ========================
# 1. 读取文本数据
# ========================
print("="*80)
print("读取描述性语句...")
file_path = "train_set_T_clean_描述性语句.xlsx"
df_original = pd.read_excel(file_path, header=None, names=['text'])
df = df_original.copy()
df['original_index'] = df.index
df['excel_row_number'] = df.index + 1
sentences = df['text'].tolist()
total_samples = len(sentences)
print(f"共 {total_samples} 条语句")
print("="*80)

# ========================
# 2. 遍历每个编码器模型
# ========================
for model_idx, model_name in enumerate(MODEL_NAMES, 1):
    print(f"\n{'='*80}")
    print(f"[{model_idx}/{len(MODEL_NAMES)}] 模型: {model_name}")
    print("="*80)

    safe_model_name = model_name.replace('/', '_')
    base_output_dir = f"./results_best_k_{safe_model_name}/"
    os.makedirs(base_output_dir, exist_ok=True)

    # 编码
    print(f"加载模型并编码...")
    try:
        model = SentenceTransformer(model_name)
        normalize_emb = USE_NORMALIZE.get(model_name, False)
        X = model.encode(sentences, show_progress_bar=True, batch_size=16, normalize_embeddings=normalize_emb)
        print(f"✅ 编码完成 - 样本数: {X.shape[0]}, 维度: {X.shape[1]}")
    except Exception as e:
        print(f"❌ 编码失败: {e}")
        continue

    # 遍历聚类方法
    for method in CLUSTERING_METHODS:
        print(f"\n--- 聚类方法: {method.upper()} ---")
        method_output_dir = os.path.join(base_output_dir, f"method_{method}")
        os.makedirs(method_output_dir, exist_ok=True)

        k_performance = []
        k_clustering_results = {}

        if method in ['spectral', 'agglomerative']:
            # 遍历 K=3,4,5
            for k in K_CANDIDATES:
                print(f"  测试 K={k}...")

                if method == 'spectral':
                    sim_matrix = pairwise_distances(X, metric='cosine')
                    aff_matrix = 1 - sim_matrix
                    clustering = SpectralClustering(n_clusters=k, affinity='precomputed', random_state=42)
                    labels = clustering.fit_predict(aff_matrix)
                else:  # agglomerative
                    clustering = AgglomerativeClustering(n_clusters=k, metric='cosine', linkage='average')
                    labels = clustering.fit_predict(X)

                k_clustering_results[k] = labels

                # 计算指标
                sil = silhouette_score(X, labels, metric='cosine')
                intra_sim = []
                for i in range(k):
                    mask = labels == i
                    vecs = X[mask]
                    if len(vecs) > 1:
                        dists = pairwise_distances(vecs, metric='cosine')
                        intra_sim.append(1 - dists.mean())
                    else:
                        intra_sim.append(1.0)
                avg_intra = np.mean(intra_sim)
                ch = calinski_harabasz_score(X, labels)
                db = davies_bouldin_score(X, labels)
                dunn = compute_dunn_index(X, labels, metric='cosine')

                result = {
                    'K值': k,
                    '轮廓系数': sil,
                    '簇内一致性': avg_intra,
                    'CH指数': ch,
                    'DB指数': db,
                    'Dunn指数': dunn,
                    '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                    '簇分布': [np.sum(labels == i) for i in range(k)]
                }
                k_performance.append(result)

                # 保存到全局汇总（用于最终总表）
                all_k_performance_results.append({
                    '模型名称': model_name,
                    '聚类方法': method,
                    'K值': k,
                    '轮廓系数': sil,
                    '簇内一致性': avg_intra,
                    'CH指数': ch,
                    'DB指数': db,
                    'Dunn指数': dunn,
                    '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                    '簇分布': str([np.sum(labels == i) for i in range(k)])
                })

                print(f"    轮廓系数: {sil:.4f}, 簇内一致性: {avg_intra:.4f}, CH: {ch:.2f}, DB: {db:.4f}, Dunn: {dunn:.4f}")

                # 可视化
                X_scaled_pca = StandardScaler().fit_transform(X)
                for dim, name in [(2, '二维'), (3, '三维')]:
                    pca = PCA(n_components=dim)
                    X_pca = pca.fit_transform(X_scaled_pca)
                    fig = plt.figure(figsize=(10, 8) if dim == 2 else (12, 10))
                    if dim == 2:
                        ax = fig.add_subplot(111)
                        unique_labels = sorted(np.unique(labels))
                        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
                        for i, cid in enumerate(unique_labels):
                            mask = labels == cid
                            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], 
                                     label=f'Cluster {cid}', alpha=0.7, s=VIS_SCATTER_SIZE, edgecolors='black', linewidths=VIS_SCATTER_LINEWIDTH)
                        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        for spine in ax.spines.values():
                            spine.set_linewidth(VIS_SPINE_LW)
                        ax.tick_params(axis='both', labelsize=VIS_TICK_LABEL_SIZE, width=VIS_TICK_WIDTH, length=VIS_TICK_LEN)
                        for label in ax.get_xticklabels() + ax.get_yticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    else:
                        ax = fig.add_subplot(111, projection='3d')
                        unique_labels = sorted(np.unique(labels))
                        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
                        for i, cid in enumerate(unique_labels):
                            mask = labels == cid
                            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], c=[colors[i]], 
                                     label=f'Cluster {cid}', alpha=0.7, s=VIS_SCATTER_SIZE, edgecolors='black', linewidths=VIS_SCATTER_LINEWIDTH)
                        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.tick_params(axis='both', labelsize=VIS_TICK_LABEL_SIZE, width=VIS_TICK_WIDTH, length=VIS_TICK_LEN)
                        for label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    plt.tight_layout()
                    plt.savefig(os.path.join(method_output_dir, f'K{k}_{name}PCA.tiff'), dpi=600, format='tiff')
                    plt.close()

            # 选最佳K
            k_perf_df = pd.DataFrame(k_performance)
            valid_df = k_perf_df[k_perf_df['是否满足簇内一致性≥0.95']].copy()
            if len(valid_df) > 0:
                best_idx = valid_df['轮廓系数'].idxmax()
            else:
                best_idx = k_perf_df['轮廓系数'].idxmax()
            best_result = k_perf_df.loc[best_idx].to_dict()
            best_k = best_result['K值']
            best_labels = k_clustering_results[best_k]


        elif method == 'hdbscan':
            print("  运行 HDBSCAN (自动确定簇数)...")
            
            # 关键修改：如果原始嵌入未归一化，这里先归一化！
            if not normalize_emb:
                from sklearn.preprocessing import normalize
                X_for_hdbscan = normalize(X, norm='l2')
                print("    ⚠️ 原始嵌入未归一化，已对HDBSCAN输入做L2归一化（等效于余弦距离）")
            else:
                X_for_hdbscan = X  # 已归一化，直接使用
        
            min_cluster_size = max(3, total_samples // 15)
            clusterer = hdbscan.HDBSCAN(
                metric='euclidean',          # ✅ 改为 euclidean
                min_cluster_size=min_cluster_size,
                min_samples=2,
                cluster_selection_method='eom',
                algorithm='best',            # 自动选择
                core_dist_n_jobs=-1          # 加速
            )
            labels = clusterer.fit_predict(X_for_hdbscan)
    
            
            unique_labels = np.unique(labels)
            n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
            noise_count = np.sum(labels == -1)
            print(f"    聚成 {n_clusters} 个簇，噪声点: {noise_count} 个")

            # 评估指标（仅非噪声点）
            non_noise_mask = labels != -1
            if n_clusters >= 2 and np.sum(non_noise_mask) > 1:
                sil = silhouette_score(X[non_noise_mask], labels[non_noise_mask], metric='cosine')
                ch = calinski_harabasz_score(X[non_noise_mask], labels[non_noise_mask])
                db = davies_bouldin_score(X[non_noise_mask], labels[non_noise_mask])
                dunn = compute_dunn_index(X[non_noise_mask], labels[non_noise_mask], metric='cosine')
            else:
                sil, ch, db, dunn = -1, -1, -1, -1

            # 簇内一致性
            avg_intra = 0.0
            if n_clusters > 0:
                intra_vals = []
                for lbl in unique_labels:
                    if lbl == -1: continue
                    mask = labels == lbl
                    vecs = X[mask]
                    if len(vecs) > 1:
                        dists = pairwise_distances(vecs, metric='cosine')
                        intra_vals.append(1 - dists.mean())
                    else:
                        intra_vals.append(1.0)
                avg_intra = np.mean(intra_vals) if intra_vals else 1.0

            best_result = {
                'K值': n_clusters,
                '轮廓系数': sil,
                '簇内一致性': avg_intra,
                'CH指数': ch,
                'DB指数': db,
                'Dunn指数': dunn,
                '是否满足簇内一致性≥0.95': avg_intra >= MIN_INTRA_CONSISTENCY,
                '簇分布': [np.sum(labels == i) for i in range(n_clusters)] if n_clusters > 0 else [],
                '噪声点数量': int(noise_count)
            }
            best_k = n_clusters
            best_labels = labels

            # ========================
            # 🔒 关键修复：HDBSCAN 可视化空数据保护
            # ========================
            if n_clusters == 0:
                print("    ⚠️ 无有效簇（全为噪声点），跳过可视化。")
                # 保存提示文件
                with open(os.path.join(method_output_dir, "HDBSCAN_无有效簇.txt"), 'w', encoding='utf-8') as f:
                    f.write("HDBSCAN 将所有样本判为噪声点，无法生成聚类可视化。\n")
            else:
                X_scaled_pca = StandardScaler().fit_transform(X)
                vis_X = X_scaled_pca[non_noise_mask]
                vis_labels = labels[non_noise_mask]
                
                for dim, name in [(2, '二维'), (3, '三维')]:
                    pca = PCA(n_components=dim)
                    X_pca = pca.fit_transform(vis_X)
                    fig = plt.figure(figsize=(10, 8) if dim == 2 else (12, 10))
                    if dim == 2:
                        ax = fig.add_subplot(111)
                        unique_labels_vis = sorted(np.unique(vis_labels))
                        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels_vis)))
                        for i, cid in enumerate(unique_labels_vis):
                            mask = vis_labels == cid
                            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[colors[i]], 
                                     label=f'Cluster {cid}', alpha=0.7, s=VIS_SCATTER_SIZE, edgecolors='black', linewidths=VIS_SCATTER_LINEWIDTH)
                        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        for spine in ax.spines.values():
                            spine.set_linewidth(VIS_SPINE_LW)
                        ax.tick_params(axis='both', labelsize=VIS_TICK_LABEL_SIZE, width=VIS_TICK_WIDTH, length=VIS_TICK_LEN)
                        for label in ax.get_xticklabels() + ax.get_yticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    else:
                        ax = fig.add_subplot(111, projection='3d')
                        unique_labels_vis = sorted(np.unique(vis_labels))
                        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels_vis)))
                        for i, cid in enumerate(unique_labels_vis):
                            mask = vis_labels == cid
                            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], c=[colors[i]], 
                                     label=f'Cluster {cid}', alpha=0.7, s=VIS_SCATTER_SIZE, edgecolors='black', linewidths=VIS_SCATTER_LINEWIDTH)
                        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontweight='bold', fontsize=VIS_AXIS_LABEL_SIZE, fontfamily=VIS_AXIS_FONT)
                        ax.tick_params(axis='both', labelsize=VIS_TICK_LABEL_SIZE, width=VIS_TICK_WIDTH, length=VIS_TICK_LEN)
                        for label in ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels():
                            label.set_fontweight('bold')
                            label.set_fontname(VIS_AXIS_FONT)
                        ax.legend(**VIS_LEGEND_KW)
                    plt.tight_layout()
                    plt.savefig(os.path.join(method_output_dir, f'HDBSCAN_{name}PCA.tiff'), dpi=600, format='tiff')
                    plt.close()

        # ========================
        # 提取代表性样本（统一逻辑，确保来自原始数据）
        # ========================
        print(f"  提取代表性样本 (K={best_k})...")
        vectorizer = TfidfVectorizer(max_features=100, stop_words=None)
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out()

        representative_data = []
        # 获取有效簇标签（排除HDBSCAN的-1）
        valid_labels = [lbl for lbl in np.unique(best_labels) if lbl != -1]
        
        for cluster_id in valid_labels:
            mask = best_labels == cluster_id
            size = np.sum(mask)
            cluster_vecs = X[mask]
            
            # 计算簇中心
            center = cluster_vecs.mean(axis=0)
            # 计算余弦距离
            center_exp = center.reshape(1, -1)
            distances = pairwise_distances(cluster_vecs, center_exp, metric='cosine').flatten()
            rep_local_idx = np.argmin(distances)
            
            # 映射回全局索引（真实样本！）
            global_indices = np.where(mask)[0]
            rep_global_idx = global_indices[rep_local_idx]
            
            rep_row = df.iloc[rep_global_idx]
            excel_row = int(rep_row['excel_row_number'])
            full_text = str(rep_row['text'])
            
            # TF-IDF关键词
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
                '距离簇中心距离（余弦距离）': float(distances[rep_local_idx])
            })

        # 保存结果
        cluster_df = df[['text', 'original_index', 'excel_row_number']].copy()
        cluster_df['cluster'] = best_labels

        output_file = os.path.join(method_output_dir, f'聚类分析结果_{"K"+str(best_k) if method!="hdbscan" else "HDBSCAN"}.xlsx')
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            cluster_df.to_excel(writer, sheet_name='聚类结果', index=False)
            pd.DataFrame([best_result]).to_excel(writer, sheet_name='性能指标', index=False)
            if method in ['spectral', 'agglomerative']:
                pd.DataFrame(k_performance).to_excel(writer, sheet_name='所有K值对比', index=False)
            pd.DataFrame(representative_data).to_excel(writer, sheet_name='代表性样本', index=False)
            # 簇统计
            stats_data = []
            for lbl in valid_labels:
                count = np.sum(best_labels == lbl)
                stats_data.append({
                    '簇编号': lbl,
                    '簇大小': count,
                    '簇占比': f"{count / total_samples * 100:.2f}%"
                })
            if method == 'hdbscan':
                stats_data.append({
                    '簇编号': '噪声点',
                    '簇大小': noise_count,
                    '簇占比': f"{noise_count / total_samples * 100:.2f}%"
                })
            pd.DataFrame(stats_data).to_excel(writer, sheet_name='簇统计', index=False)

        # 记录到全局汇总
        all_best_results.append({
            '模型名称': model_name,
            '聚类方法': method,
            '最佳K值': best_k,
            '轮廓系数': best_result['轮廓系数'],
            '簇内一致性': best_result['簇内一致性'],
            'CH指数': best_result['CH指数'],
            'DB指数': best_result['DB指数'],
            'Dunn指数': best_result['Dunn指数'],
            '是否满足簇内一致性≥0.95': best_result['是否满足簇内一致性≥0.95'],
            '簇分布': str(best_result['簇分布']),
            '输出目录': method_output_dir
        })

        print(f"  ✅ 结果已保存至: {method_output_dir}")

# ========================
# 3. 生成最终汇总表
# ========================
print(f"\n{'='*80}")
print("生成最终汇总表...")
print("="*80)

# 最佳结果总表（18行）
best_summary_df = pd.DataFrame(all_best_results)
best_summary_df = best_summary_df.sort_values(['模型名称', '聚类方法']).reset_index(drop=True)

# 所有K值性能总表（仅Spectral/Agglomerative）
all_k_df = pd.DataFrame(all_k_performance_results)
all_k_df = all_k_df.sort_values(['模型名称', '聚类方法', 'K值']).reset_index(drop=True)

# 保存
summary_file = './所有编码器_所有聚类方法_汇总总表.xlsx'
with pd.ExcelWriter(summary_file, engine='openpyxl') as writer:
    best_summary_df.to_excel(writer, sheet_name='各方法最佳结果', index=False)
    all_k_df.to_excel(writer, sheet_name='Spectral_Agg_所有K值性能', index=False)

print(f"\n✅ 汇总总表已保存至: {summary_file}")
print(f"   - 各方法最佳结果：18组（6模型×3方法）")
print(f"   - Spectral_Agg_所有K值性能：仅包含Spectral和Agglomerative的K=3,4,5结果")

print(f"\n{'='*80}")
print("🎉 所有编码器 × 所有聚类方法 完成！共 18 组完整结果。")
print("="*80)
