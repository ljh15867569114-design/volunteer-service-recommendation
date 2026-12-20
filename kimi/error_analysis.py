import pandas as pd
import ast
import re
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

RESULT_FILE = r"实验结果_representative_fewshot_几何中心\志愿推荐预测结果_Kimi_representative_fewshot_几何中心_第1次.xlsx"

VALID_LABELS = {'社区服务', '教育支持', '环境保护', '健康与医疗', '急救援助', '文化艺术', '体育赛事'}

label_mapping = {
    '急救助援': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

def parse_list(val):
    if isinstance(val, list):
        return val
    if pd.isna(val) or val == '':
        return []
    try:
        return ast.literal_eval(str(val))
    except:
        return []

def normalize(labels):
    result = []
    for lb in labels:
        lb = str(lb).strip()
        lb = label_mapping.get(lb, lb)
        if lb:
            result.append(lb)
    return result

def extract_least_preferred(text):
    """从原始描述性文本中提取最不想参与的服务类型"""
    match = re.search(r'最不想参与的志愿服务类型[为是：:]+([^，。；\n]+)', str(text))
    if match:
        raw = match.group(1).strip()
        if raw in ('无', 'none', ''):
            return []
        items = re.split(r'[、，,;；]', raw)
        return normalize([x.strip() for x in items if x.strip() not in ('无', 'none', '')])
    return []

df = pd.read_excel(RESULT_FILE)
print(f"总样本数: {len(df)}\n")

# 统计容器
error_stats = {
    'hallucination': 0,          # 输出了7类之外的标签
    'constraint_violation': 0,   # 推荐了用户明确排除的类别
    'false_positive': 0,         # 推荐了用户未选的类别（非排除项）
    'false_negative': 0,         # 漏掉了用户实际选择的类别
}

# 按类别统计 FP 和 FN
fp_by_label = {lb: 0 for lb in VALID_LABELS}
fn_by_label = {lb: 0 for lb in VALID_LABELS}

# 每条样本的错误记录
sample_errors = []

n_correct = 0       # 完全正确的样本
n_error_samples = 0 # 有至少一处错误的样本

for _, row in df.iterrows():
    gt   = set(normalize(parse_list(row['ground_truth'])))
    pred = set(normalize(parse_list(row['recommendations'])))
    least = set(extract_least_preferred(row['original_text']))

    errors = []

    # 1. 幻觉：预测了7类之外的标签
    halluc = pred - VALID_LABELS
    if halluc:
        error_stats['hallucination'] += len(halluc)
        errors.append(f'Hallucination: {halluc}')

    # 只在有效标签范围内分析其他错误
    pred_valid = pred & VALID_LABELS

    # 2. 约束违反：推荐了用户明确排除的类别
    cv = pred_valid & least
    if cv:
        error_stats['constraint_violation'] += len(cv)
        errors.append(f'Constraint Violation: {cv}')

    # 3. False Positive：推荐了用户未选且未排除的类别
    fp = (pred_valid - gt) - least
    if fp:
        error_stats['false_positive'] += len(fp)
        for lb in fp:
            if lb in fp_by_label:
                fp_by_label[lb] += 1
        errors.append(f'False Positive: {fp}')

    # 4. False Negative：漏掉了用户实际选择的类别
    fn = gt - pred_valid
    if fn:
        error_stats['false_negative'] += len(fn)
        for lb in fn:
            if lb in fn_by_label:
                fn_by_label[lb] += 1
        errors.append(f'False Negative: {fn}')

    if errors:
        n_error_samples += 1
        sample_errors.append({'errors': '; '.join(errors), 'gt': gt, 'pred': pred_valid, 'least': least})
    else:
        n_correct += 1

n = len(df)
print("=" * 55)
print("误差类型统计（基于标签级别）")
print("=" * 55)
print(f"{'错误类型':<22} {'错误标签次数':>10}  {'占预测总标签%':>12}")
total_pred_labels = sum(len(normalize(parse_list(row['recommendations']))) for _, row in df.iterrows())
print(f"{'Hallucination':<22} {error_stats['hallucination']:>10}  {error_stats['hallucination']/total_pred_labels*100:>11.1f}%")
print(f"{'Constraint Violation':<22} {error_stats['constraint_violation']:>10}  {error_stats['constraint_violation']/total_pred_labels*100:>11.1f}%")
print(f"{'False Positive':<22} {error_stats['false_positive']:>10}  {error_stats['false_positive']/total_pred_labels*100:>11.1f}%")
print(f"{'False Negative':<22} {error_stats['false_negative']:>10}  —")

print(f"\n样本级别：完全正确 {n_correct}/{n} ({n_correct/n*100:.1f}%)，有错误 {n_error_samples}/{n} ({n_error_samples/n*100:.1f}%)")

print("\n" + "=" * 55)
print("各类别 False Positive / False Negative 次数")
print("=" * 55)
print(f"{'类别':<12} {'FP':>6} {'FN':>6}")
for lb in sorted(VALID_LABELS):
    print(f"{lb:<12} {fp_by_label[lb]:>6} {fn_by_label[lb]:>6}")

print("\n" + "=" * 55)
print("典型错误样本（前5条有错误的样本）")
print("=" * 55)
for i, s in enumerate(sample_errors[:5]):
    print(f"\n样本 {i+1}:")
    print(f"  Ground Truth : {s['gt']}")
    print(f"  Predicted    : {s['pred']}")
    print(f"  Least Pref.  : {s['least']}")
    print(f"  Errors       : {s['errors']}")
