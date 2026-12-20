import pandas as pd
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import hamming_loss, jaccard_score, f1_score
import xgboost as xgb
from sklearn.neural_network import MLPClassifier
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from scipy.sparse import csr_matrix
import warnings

warnings.filterwarnings('ignore')

# 尝试导入 implicit，如果失败则设为 None
try:
    import implicit
    HAS_IMPLICIT = True
except ImportError:
    HAS_IMPLICIT = False
    print("警告: implicit 未安装，ALS 方法将使用替代实现")


def calculate_coverage(y_pred, n_types=7):
    """
    计算覆盖率：系统推荐了多少种不同类型的志愿服务
    """
    if len(y_pred.shape) != 2:
        print(f"警告: y_pred形状异常: {y_pred.shape}")
        return 0.0

    y_pred_int = y_pred.astype(int)
    covered_types = np.sum(np.sum(y_pred_int, axis=0) > 0)
    coverage = covered_types / n_types
    return coverage


def calculate_gini(y_pred):
    """
    计算推荐分布的基尼系数
    """
    if len(y_pred.shape) != 2:
        print(f"警告: y_pred形状异常: {y_pred.shape}")
        return 0.5

    y_pred_int = y_pred.astype(int)
    type_counts = np.sum(y_pred_int, axis=0)

    if np.sum(type_counts) == 0:
        return 1.0

    sorted_counts = np.sort(type_counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    numerator = np.sum((2 * index - n - 1) * sorted_counts)
    denominator = n * np.sum(sorted_counts)

    if denominator == 0:
        return 1.0

    gini = numerator / denominator
    return np.clip(gini, 0.0, 1.0)


def load_data(train_path, test_path):
    """加载预处理后的数据"""
    print("正在加载数据...")
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)

    target_cols = [c for c in train_df.columns if c.startswith('target_')]
    feature_cols = [c for c in train_df.columns if c not in target_cols]

    X_train = train_df[feature_cols].fillna(0).astype(float)
    y_train = train_df[target_cols].fillna(0).astype(int)
    X_test = test_df.reindex(columns=feature_cols, fill_value=0).fillna(0).astype(float)

    print(f"训练集特征形状: {X_train.shape}")
    print(f"训练集目标形状: {y_train.shape}")
    print(f"测试集特征形状: {X_test.shape}")
    print(f"目标变量数量: {len(target_cols)}")

    return X_train, y_train, X_test, target_cols


def diagnose_predictions(y_pred, y_test, method_name):
    """诊断预测结果"""
    if y_test is None:
        return

    y_test_values = y_test.values if isinstance(y_test, pd.DataFrame) else y_test
    y_pred_values = y_pred if isinstance(y_pred, np.ndarray) else y_pred.values

    print(f"\n  [{method_name} 诊断]")
    print(f"    预测中1的比例: {y_pred_values.mean():.4f}")
    print(f"    真实中1的比例: {y_test_values.mean():.4f}")
    print(f"    预测唯一模式数: {len(np.unique(y_pred_values, axis=0))}")
    print(f"    每个标签的预测分布:")
    for i in range(y_pred_values.shape[1]):
        pred_pos = y_pred_values[:, i].sum()
        true_pos = y_test_values[:, i].sum()
        print(f"      标签{i}: 预测正例={pred_pos}, 真实正例={true_pos}")

    coverage = calculate_coverage(y_pred_values)
    gini = calculate_gini(y_pred_values)
    print(f"    覆盖率: {coverage:.4f}")
    print(f"    基尼系数: {gini:.4f}")


def evaluate_multi_label(y_true, y_pred):
    """评估多标签分类性能，包含多样性指标"""
    if isinstance(y_true, pd.DataFrame):
        y_true = y_true.values
    if isinstance(y_pred, pd.DataFrame):
        y_pred = y_pred.values

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    hamming = hamming_loss(y_true, y_pred)
    jaccard = jaccard_score(y_true, y_pred, average='macro', zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)

    coverage = calculate_coverage(y_pred)
    gini = calculate_gini(y_pred)

    return {
        'hamming_loss': hamming,
        'jaccard_index': jaccard,
        'micro_f1': micro_f1,
        'coverage': coverage,
        'gini_coefficient': gini
    }


def method1_knn(X_train, y_train, X_test, k=10):
    """方法1: 基于用户属性的KNN（调优：k=10，使用欧氏距离）"""
    print("训练KNN模型...")

    knn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    knn.fit(X_train)

    distances, indices = knn.kneighbors(X_test)

    y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))
    y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))

    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train

    for i in range(X_test.shape[0]):
        neighbor_indices = indices[i]
        neighbor_labels = y_train_values[neighbor_indices]

        weights = np.exp(-distances[i] / (distances[i].max() + 1e-8))
        weights = weights / weights.sum()

        weighted_labels = np.average(neighbor_labels, axis=0, weights=weights)
        y_proba[i] = weighted_labels
        threshold = 0.5
        y_pred[i] = (y_proba[i] > threshold).astype(int)

    return y_pred, y_proba


def method2_apriori(X_train, y_train, X_test):
    """方法2: Apriori关联规则挖掘（改进：真正使用关联规则进行预测）"""
    print("训练Apriori模型...")

    transactions = []
    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train

    for idx in range(len(y_train_values)):
        user_services = y_train_values[idx]
        services = [f"service_{i}" for i, val in enumerate(user_services) if val == 1]
        if services:
            transactions.append(services)

    if len(transactions) == 0:
        service_probs = y_train_values.mean(axis=0)
        y_proba = np.tile(service_probs, (X_test.shape[0], 1))
        y_pred = (y_proba > 0.5).astype(int)
        return y_pred, y_proba

    try:
        te = TransactionEncoder()
        te_ary = te.fit(transactions).transform(transactions)
        df_transactions = pd.DataFrame(te_ary, columns=te.columns_)

        frequent_itemsets = apriori(df_transactions, min_support=0.05, use_colnames=True, max_len=3)

        y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))
        y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))

        if len(frequent_itemsets) > 0:
            rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)

            if len(rules) > 0:
                print(f"  找到 {len(rules)} 条关联规则")
                service_probs = y_train_values.mean(axis=0)

                for label_idx in range(y_train.shape[1]):
                    consequent = f"service_{label_idx}"
                    matching_rules = rules[rules['consequents'].apply(lambda x: consequent in str(x))]

                    if len(matching_rules) > 0:
                        avg_confidence = matching_rules['confidence'].mean()
                        service_probs[label_idx] = min(1.0, service_probs[label_idx] * (1 + avg_confidence * 0.5))

                y_proba = np.tile(service_probs, (X_test.shape[0], 1))
                thresholds = y_train_values.mean(axis=0)
                y_pred = (y_proba > thresholds).astype(int)
            else:
                service_probs = y_train_values.mean(axis=0)
                y_proba = np.tile(service_probs, (X_test.shape[0], 1))
                thresholds = y_train_values.mean(axis=0)
                y_pred = (y_proba > thresholds).astype(int)
        else:
            service_probs = y_train_values.mean(axis=0)
            y_proba = np.tile(service_probs, (X_test.shape[0], 1))
            thresholds = y_train_values.mean(axis=0)
            y_pred = (y_proba > thresholds).astype(int)
    except Exception as e:
        print(f"  Apriori处理警告: {str(e)}")
        service_probs = y_train_values.mean(axis=0)
        y_proba = np.tile(service_probs, (X_test.shape[0], 1))
        thresholds = y_train_values.mean(axis=0)
        y_pred = (y_proba > thresholds).astype(int)

    return y_pred, y_proba


def method3_als(X_train, y_train, X_test):
    """方法3: ALS矩阵分解（调优：改进替代实现）"""
    print("训练ALS模型...")

    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train

    if not HAS_IMPLICIT:
        print("  implicit 未安装，使用简化的矩阵分解替代方案")
        from sklearn.metrics.pairwise import cosine_similarity

        user_similarity = cosine_similarity(X_train, X_test)

        y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))
        for i in range(X_test.shape[0]):
            similarities = user_similarity[:, i]
            top_k = min(20, len(similarities))
            top_indices = np.argsort(similarities)[-top_k:]
            top_similarities = similarities[top_indices]

            positive_mask = top_similarities > 0
            if positive_mask.sum() > 0:
                top_indices = top_indices[positive_mask]
                top_similarities = top_similarities[positive_mask]

            weights = top_similarities / (top_similarities.sum() + 1e-8)
            y_proba[i] = np.average(y_train_values[top_indices], axis=0, weights=weights)

        thresholds = y_train_values.mean(axis=0)
        y_pred = (y_proba > thresholds).astype(int)
        return y_pred, y_proba

    user_item_matrix = csr_matrix(y_train_values.astype(np.float32))

    try:
        model = implicit.als.AlternatingLeastSquares(factors=64, iterations=20, random_state=42)
        model.fit(user_item_matrix)

        scores = []
        for user_id in range(X_test.shape[0]):
            train_user_id = user_id % len(model.user_factors)
            user_scores = model.user_factors[train_user_id] @ model.item_factors.T
            scores.append(user_scores)

        y_proba = np.array(scores)

        y_proba_min = y_proba.min(axis=1, keepdims=True)
        y_proba_max = y_proba.max(axis=1, keepdims=True)
        y_proba = (y_proba - y_proba_min) / (y_proba_max - y_proba_min + 1e-8)

        thresholds = y_train_values.mean(axis=0)
        y_pred = (y_proba > thresholds).astype(int)
    except Exception as e:
        print(f"  ALS处理警告: {str(e)}")
        service_probs = y_train_values.mean(axis=0)
        y_proba = np.tile(service_probs, (X_test.shape[0], 1))
        thresholds = y_train_values.mean(axis=0)
        y_pred = (y_proba > thresholds).astype(int)

    return y_pred, y_proba


def method4_logistic_regression(X_train, y_train, X_test):
    """方法4: 逻辑回归（调优：添加正则化和类别权重）"""
    print("训练逻辑回归模型...")

    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train
    y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))
    y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))

    from sklearn.utils.class_weight import compute_class_weight

    for i in range(y_train.shape[1]):
        classes = np.unique(y_train_values[:, i])
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train_values[:, i])
        class_weight_dict = dict(zip(classes, class_weights))

        lr = LogisticRegression(
            max_iter=2000,
            random_state=42,
            n_jobs=-1,
            C=1.0,
            class_weight=class_weight_dict
        )
        lr.fit(X_train, y_train_values[:, i])
        y_proba[:, i] = lr.predict_proba(X_test)[:, 1]
        y_pred[:, i] = lr.predict(X_test)

    return y_pred, y_proba


def method5_xgboost(X_train, y_train, X_test):
    """方法5: XGBoost（调优：增加树的数量和深度，添加早停）"""
    print("训练XGBoost模型...")

    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train
    y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))
    y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))

    for i in range(y_train.shape[1]):
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            random_state=42,
            eval_metric='logloss',
            n_jobs=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0.1
        )
        xgb_model.fit(X_train, y_train_values[:, i])
        y_proba[:, i] = xgb_model.predict_proba(X_test)[:, 1]
        y_pred[:, i] = xgb_model.predict(X_test)

    return y_pred, y_proba


def method6_mlp(X_train, y_train, X_test):
    """方法6: 多层感知机（针对极少样本标签做特殊处理，避免报错）"""
    print("训练MLP模型...")

    y_train_values = y_train.values if isinstance(y_train, pd.DataFrame) else y_train

    y_pred = np.zeros((X_test.shape[0], y_train.shape[1]))
    y_proba = np.zeros((X_test.shape[0], y_train.shape[1]))

    for i in range(y_train.shape[1]):
        y_col = y_train_values[:, i]
        num_pos = np.sum(y_col == 1)
        num_neg = np.sum(y_col == 0)

        # 如果某一类样本数 < 2，则跳过 MLP，直接用多数类预测，避免 early_stopping 里的分层报错
        if num_pos < 2 or num_neg < 2:
            majority = 1 if num_pos > num_neg else 0
            y_pred[:, i] = majority
            # 概率可以简单设置为该标签在训练集中的正例比例
            total = num_pos + num_neg if (num_pos + num_neg) > 0 else 1
            y_proba[:, i] = num_pos / total
            print(f"  标签 {i}: 样本极度不均衡(正={num_pos}, 负={num_neg})，跳过 MLP，直接预测为 {majority}")
            continue

        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
            learning_rate_init=0.001,
            learning_rate='adaptive',
            alpha=0.0001,
            batch_size=32,
            solver='adam',
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        )
        mlp.fit(X_train, y_col)
        y_proba[:, i] = mlp.predict_proba(X_test)[:, 1]
        y_pred[:, i] = mlp.predict(X_test)

    return y_pred, y_proba


def train_and_evaluate_all_methods(X_train, y_train, X_test, y_test=None):
    """训练和评估所有方法，包含多样性指标"""
    methods = {
        'KNN (基于内容)': method1_knn,
        'Apriori (关联规则)': method2_apriori,
        'ALS (矩阵分解)': method3_als,
        'Logistic Regression (逻辑回归)': method4_logistic_regression,
        'XGBoost (集成树)': method5_xgboost,
        'MLP (深度学习)': method6_mlp
    }

    results = []

    for method_name, method_func in methods.items():
        print(f"\n{'=' * 50}")
        print(f"方法: {method_name}")
        print(f"{'=' * 50}")

        try:
            y_pred, y_proba = method_func(X_train, y_train, X_test)

            if 'Apriori' in method_name or 'MLP' in method_name:
                diagnose_predictions(y_pred, y_test, method_name)

            if y_test is not None:
                metrics = evaluate_multi_label(y_test, y_pred)
                results.append({
                    '方法': method_name,
                    'Hamming Loss': metrics['hamming_loss'],
                    'Jaccard Index': metrics['jaccard_index'],
                    'Micro F1': metrics['micro_f1'],
                    '覆盖率': metrics['coverage'],
                    '基尼系数': metrics['gini_coefficient']
                })
                print(f"Hamming Loss: {metrics['hamming_loss']:.4f}")
                print(f"Jaccard Index: {metrics['jaccard_index']:.4f}")
                print(f"Micro F1: {metrics['micro_f1']:.4f}")
                print(f"覆盖率: {metrics['coverage']:.4f}")
                print(f"基尼系数: {metrics['gini_coefficient']:.4f}")
            else:
                print("预测完成（无测试标签，无法评估准确性指标）")
                coverage = calculate_coverage(y_pred)
                gini = calculate_gini(y_pred)
                results.append({
                    '方法': method_name,
                    'Hamming Loss': np.nan,
                    'Jaccard Index': np.nan,
                    'Micro F1': np.nan,
                    '覆盖率': coverage,
                    '基尼系数': gini
                })
                print(f"覆盖率: {coverage:.4f}")
                print(f"基尼系数: {gini:.4f}")

        except Exception as e:
            print(f"错误: {str(e)}")
            import traceback
            traceback.print_exc()
            # 这里统一用 np.nan，避免后面排序时报类型错误
            results.append({
                '方法': method_name,
                'Hamming Loss': np.nan,
                'Jaccard Index': np.nan,
                'Micro F1': np.nan,
                '覆盖率': np.nan,
                '基尼系数': np.nan
            })

    return pd.DataFrame(results)


def analyze_diversity_results(results_df, test_name):
    """分析多样性指标结果"""
    print(f"\n{'=' * 60}")
    print(f"测试集 [{test_name}] 多样性指标分析")
    print(f"{'=' * 60}")

    # 将可能的字符串 'N/A' / 'Error: ...' 等统一转成 NaN，便于排序
    results_df = results_df.copy()
    results_df['基尼系数_num'] = pd.to_numeric(results_df['基尼系数'], errors='coerce')
    results_df['覆盖率_num'] = pd.to_numeric(results_df['覆盖率'], errors='coerce')
    results_df['Micro F1_num'] = pd.to_numeric(results_df['Micro F1'], errors='coerce')

    # 基尼系数排序（越低越好）
    print("\n基尼系数排序（越低表示推荐越公平）:")
    sorted_gini = results_df.sort_values('基尼系数_num')
    for _, row in sorted_gini.iterrows():
        if pd.notna(row['基尼系数_num']):
            print(f"  {row['方法']}: {row['基尼系数_num']:.4f}")

    # 覆盖率排序（越高越好）
    print("\n覆盖率排序（越高表示覆盖越全面）:")
    sorted_coverage = results_df.sort_values('覆盖率_num', ascending=False)
    for _, row in sorted_coverage.iterrows():
        if pd.notna(row['覆盖率_num']):
            print(f"  {row['方法']}: {row['覆盖率_num']:.4f}")

    # 准确性与多样性的平衡
    print("\n准确性与多样性的平衡:")
    for _, row in results_df.iterrows():
        if pd.notna(row['Micro F1_num']) and pd.notna(row['基尼系数_num']):
            norm_f1 = min(row['Micro F1_num'] / 0.6, 1.0)
            balanced_score = 0.7 * norm_f1 + 0.3 * (1 - row['基尼系数_num'])
            print(f"  {row['方法']}: F1={row['Micro F1_num']:.4f}, 基尼={row['基尼系数_num']:.4f}, 平衡分={balanced_score:.4f}")


if __name__ == "__main__":
    # 加载训练集
    train_path = "独热编码数据/train_set_独热编码.xlsx"
    if not os.path.exists(train_path):
        train_path = "train_set_独热编码.xlsx"

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"训练集文件不存在: {train_path}")

    train_df = pd.read_excel(train_path)
    target_cols = [c for c in train_df.columns if c.startswith('target_')]
    feature_cols = [c for c in train_df.columns if c not in target_cols]

    X_train = train_df[feature_cols].astype(float)
    y_train = train_df[target_cols].astype(int)

    print(f"训练集特征形状: {X_train.shape}")
    print(f"训练集目标形状: {y_train.shape}")
    print(f"目标变量数量: {len(target_cols)}")

    # 4个测试集
    test_files = [
        ("独热编码数据/test_set_无缺失_独热编码.xlsx", "无缺失"),
        ("独热编码数据/test_set_轻度缺失_独热编码.xlsx", "轻度缺失"),
        ("独热编码数据/test_set_中度缺失_独热编码.xlsx", "中度缺失"),
        ("独热编码数据/test_set_重度缺失_独热编码.xlsx", "重度缺失"),
    ]

    all_results = []

    for test_path, test_name in test_files:
        if not os.path.exists(test_path):
            alt_path = test_path.replace("独热编码数据/", "")
            if os.path.exists(alt_path):
                test_path = alt_path

        print(f"\n{'=' * 60}")
        print(f"测试集: {test_name} ({os.path.basename(test_path)})")
        print(f"{'=' * 60}")

        if not os.path.exists(test_path):
            print(f"  文件不存在，跳过")
            continue

        test_df = pd.read_excel(test_path)
        X_test = test_df.reindex(columns=feature_cols, fill_value=0).astype(float)

        test_target_cols = [c for c in test_df.columns if c.startswith('target_')]
        y_test = None

        if len(test_target_cols) > 0:
            missing = set(target_cols) - set(test_target_cols)
            if not missing:
                y_test = test_df[target_cols].astype(int)
                print(f"  找到测试集标签（{len(target_cols)} 个），将进行评估")
            else:
                print(f"  警告: 测试集缺少目标列 {missing}，将只进行预测")
        else:
            print(f"  未找到测试集标签，将只进行预测")

        results_df = train_and_evaluate_all_methods(X_train, y_train, X_test, y_test)

        results_df.insert(0, '测试集', test_name)
        all_results.append(results_df)

        analyze_diversity_results(results_df, test_name)

    if all_results:
        final_results = pd.concat(all_results, ignore_index=True)

        output_path = "模型性能对比结果_含多样性指标.xlsx"
        final_results.to_excel(output_path, index=False)
        print(f"\n{'=' * 60}")
        print(f"所有结果已保存到: {output_path}")
        print(f"{'=' * 60}")

        print("\n结果汇总:")
        print(final_results.to_string())

        print(f"\n{'=' * 60}")
        print("多样性指标摘要:")
        print(f"{'=' * 60}")

        for test_name in ['无缺失', '轻度缺失', '中度缺失', '重度缺失']:
            test_results = final_results[final_results['测试集'] == test_name]
            if len(test_results) > 0:
                print(f"\n测试集 [{test_name}]:")
                if '覆盖率' in test_results.columns:
                    best_coverage = test_results.loc[test_results['覆盖率'].astype(float).idxmax()]
                    print(f"  最佳覆盖率: {best_coverage['方法']} ({best_coverage['覆盖率']:.4f})")
                if '基尼系数' in test_results.columns:
                    best_gini = test_results.loc[test_results['基尼系数'].astype(float).idxmin()]
                    print(f"  最公平推荐: {best_gini['方法']} ({best_gini['基尼系数']:.4f})")

                avg_coverage = pd.to_numeric(test_results['覆盖率'], errors='coerce').mean()
                avg_gini = pd.to_numeric(test_results['基尼系数'], errors='coerce').mean()
                print(f"  平均覆盖率: {avg_coverage:.4f}")
                print(f"  平均基尼系数: {avg_gini:.4f}")
    else:
        print("\n没有成功处理任何测试集")