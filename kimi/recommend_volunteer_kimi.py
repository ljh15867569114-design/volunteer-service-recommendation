import pandas as pd
import json
import re
import time
import os
import ast
import numpy as np
from openai import OpenAI
from datetime import datetime
from sklearn.metrics import f1_score, hamming_loss
from itertools import chain

# ================== 【核心配置：Kimi + baseline 模板 + 3次重复实验】==================
API_KEY = __import__("os").environ["MOONSHOT_API_KEY"]
BASE_URL = "https://api.moonshot.cn/v1"
MODEL = "kimi-k2-turbo-preview"
REQUESTS_PER_MINUTE = 20

TASK_PARAMS = {
    "temperature": 0.3,
    "top_p": 0.95,
    "max_tokens": 4096,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": 42
}

MAX_RETRIES = 3
TIMEOUT = 60
NUM_REPEATS = 3  # 重复实验次数
EXPERIMENT_NAME = "Kimi_志愿服务推荐_baseline_3次"  # ← 关键：明确是 baseline 模板，3次

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

# 创建结果输出文件夹（baseline 模板）
RESULTS_DIR = os.path.join(script_dir, "实验结果_baseline_3次")
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)
    print(f"✓ 创建结果文件夹: {RESULTS_DIR}")

DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
PROMPT_PATH = os.path.join(script_dir, "prompt_template_baseline.txt")  # ← baseline 模板
METRICS_SUMMARY_PATH = os.path.join(RESULTS_DIR, f"评估指标_汇总_{EXPERIMENT_NAME}.xlsx")
META_INFO_PATH = os.path.join(RESULTS_DIR, f"实验元信息_{EXPERIMENT_NAME}.json")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

EXPERIMENT_META = {
    "model_name": MODEL,
    "api_url": BASE_URL,
    "task_type": "单轮独立志愿服务推荐（baseline 模板，无参考样本）",
    "model_params": TASK_PARAMS,
    "seed": TASK_PARAMS["seed"],
    "experiment_rounds": NUM_REPEATS,
    "prompt_type": "baseline 模板（无少样本示例）",
    "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "python_version": os.popen("python --version").read().strip() if os.name != 'nt' else "Windows Python",
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "openai_version": getattr(OpenAI, '__version__', "unknown"),
    "data_path": DATA_PATH,
    "prompt_path": PROMPT_PATH,
    "results_dir": RESULTS_DIR
}

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=TIMEOUT)

# ================== 【新增指标函数】==================
def calculate_coverage(y_pred, n_types=None):
    if len(y_pred.shape) != 2 or y_pred.size == 0:
        return 0.0
    covered = np.sum(np.sum(y_pred.astype(int), axis=0) > 0)
    total = y_pred.shape[1]
    return covered / total if total > 0 else 0.0

def calculate_gini(y_pred):
    if len(y_pred.shape) != 2 or y_pred.size == 0:
        return 1.0
    counts = np.sum(y_pred.astype(int), axis=0)
    if np.sum(counts) == 0:
        return 1.0
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    numerator = np.sum((2 * index - n - 1) * sorted_counts)
    denominator = n * np.sum(sorted_counts)
    if denominator == 0:
        return 1.0
    gini = numerator / denominator
    return np.clip(gini, 0.0, 1.0)

# ================== 【工具函数】==================
def clean_user_text(text):
    if pd.isna(text):
        return ""
    cleaned = re.sub(r"想参与志愿服务类型为：[^，。]*[，。]?", "", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def normalize_labels(labels):
    if not isinstance(labels, list):
        labels = [] if pd.isna(labels) else [str(labels)]
    normalized = []
    seen = set()
    for lb in labels:
        cleaned = str(lb).strip()
        standard = label_mapping.get(cleaned, cleaned)
        if standard and standard not in seen:
            normalized.append(standard)
            seen.add(standard)
    return normalized

def extract_ground_truth(text):
    if pd.isna(text):
        return []
    match = re.search(r"想参与志愿服务类型为：([^，。；\n]+)", str(text))
    if match:
        types = match.group(1).strip()
        return [t.strip() for t in re.split(r"[、，;；]", types) if t.strip()]
    return []

def jaccard_index(y_true_list, y_pred_list):
    scores = []
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        y_true = y_true if isinstance(y_true, list) else []
        y_pred = y_pred if isinstance(y_pred, list) else []
        inter = set(y_true) & set(y_pred)
        union = set(y_true) | set(y_pred)
        jaccard = len(inter) / len(union) if len(union) > 0 else 1.0
        scores.append(jaccard)
    return np.mean(scores)

def compute_multilabel_metrics(y_true_list, y_pred_list, all_labels):
    if not all_labels:
        return {
            "hamming_loss": 1.0,
            "jaccard_index": 0.0,
            "micro_f1": 0.0,
            "coverage": 0.0,
            "gini_coefficient": 1.0
        }
    
    lb_to_idx = {lb: idx for idx, lb in enumerate(all_labels)}
    n_samples = len(y_true_list)
    n_labels = len(all_labels)
    y_true_binary = np.zeros((n_samples, n_labels))
    y_pred_binary = np.zeros((n_samples, n_labels))

    for i, (y_true, y_pred) in enumerate(zip(y_true_list, y_pred_list)):
        y_true = y_true if isinstance(y_true, list) else []
        y_pred = y_pred if isinstance(y_pred, list) else []
        for lb in y_true:
            if lb in lb_to_idx:
                y_true_binary[i, lb_to_idx[lb]] = 1
        for lb in y_pred:
            if lb in lb_to_idx:
                y_pred_binary[i, lb_to_idx[lb]] = 1

    try:
        h_loss = hamming_loss(y_true_binary, y_pred_binary)
        jaccard = jaccard_index(y_true_list, y_pred_list)
        f1_micro = f1_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
        coverage = calculate_coverage(y_pred_binary)
        gini = calculate_gini(y_pred_binary)
    except Exception as e:
        print(f"指标计算出错: {e}")
        h_loss = 1.0
        jaccard = 0.0
        f1_micro = 0.0
        coverage = 0.0
        gini = 1.0
    
    return {
        "hamming_loss": h_loss,
        "jaccard_index": jaccard,
        "micro_f1": f1_micro,
        "coverage": coverage,
        "gini_coefficient": gini
    }

def load_existing_results(output_file):
    existing_results = {}
    existing_raw_outputs = {}
    processed_texts = set()
    if os.path.exists(output_file):
        try:
            print("="*80)
            print(f"发现已有结果文件: {output_file}")
            print("正在加载已有结果...")
            df = pd.read_excel(output_file)
            required_cols = ['original_text', 'recommendations', 'raw_output']
            if all(col in df.columns for col in required_cols):
                for _, row in df.iterrows():
                    text = str(row['original_text']).strip()
                    rec = row['recommendations']
                    raw = row['raw_output']
                    if not text:
                        continue
                    if pd.notna(rec) and rec != [] and rec != '':
                        if isinstance(rec, str):
                            try:
                                rec = ast.literal_eval(rec)
                            except:
                                rec = []
                        rec = normalize_labels(rec)
                        if rec:
                            existing_results[text] = rec
                            existing_raw_outputs[text] = raw if pd.notna(raw) else ""
                            processed_texts.add(text)
                print(f"✓ 已加载 {len(processed_texts)} 条记录")
            print("="*80)
        except Exception as e:
            print(f"⚠️ 加载失败: {e}")
            print("="*80)
    return existing_results, existing_raw_outputs, processed_texts

# ================== 【单次实验函数】==================
def run_single_experiment(round_num):
    print(f"\n{'='*80}")
    print(f"开始 Kimi baseline 模板实验（无参考样本） - 第 {round_num} 次")
    print(f"{'='*80}")
    
    # 每次实验的输出文件
    OUTPUT_PATH = os.path.join(RESULTS_DIR, f"志愿推荐预测结果_Kimi_baseline_第{round_num}次.xlsx")
    
    # 加载数据
    df = pd.read_excel(DATA_PATH)
    df = df.iloc[:, 0].dropna().to_frame()
    total_samples = len(df)
    print(f"✓ 加载 {total_samples} 条数据")
    
    # 加载 baseline prompt 模板
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        base_prompt = f.read().strip()
    print(f"✓ 使用 baseline 模板: {PROMPT_PATH}")
    
    # 断点续跑
    existing_results, existing_raw_outputs, processed_texts = load_existing_results(OUTPUT_PATH)
    
    results = []
    raw_outputs = []
    cleaned_texts = []
    ground_truths = []
    
    for idx, row in df.iterrows():
        raw_text = str(row.iloc[0]).strip()
        if not raw_text:
            results.append([])
            raw_outputs.append("")
            cleaned_texts.append("")
            ground_truths.append([])
            print(f"\n--- 跳过第 {idx+1} 行（空文本）---")
            continue
        
        ground_truth = normalize_labels(extract_ground_truth(raw_text))
        ground_truths.append(ground_truth)
        
        if raw_text in processed_texts:
            results.append(existing_results[raw_text])
            raw_outputs.append(existing_raw_outputs[raw_text])
            cleaned_texts.append(clean_user_text(raw_text))
            print(f"\n--- 跳过第 {idx+1}/{total_samples} 行（已有结果）---")
            continue
        
        user_text = clean_user_text(raw_text)
        cleaned_texts.append(user_text)
        final_prompt = base_prompt.replace("{user_text}", user_text)
        print(f"\n--- 处理第 {idx+1}/{total_samples} 行 ---")
        print(f"输入: {user_text[:100]}...")
        
        recommendations = []
        output = ""
        success = False
        
        for attempt in range(MAX_RETRIES):
            try:
                completion = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "你是专业的志愿服务推荐助手，仅输出JSON格式结果，包含'recommendations'字段（数组类型），数组内为推荐的志愿服务类型，无需额外解释，不要输出任何其他内容。"},
                        {"role": "user", "content": final_prompt}
                    ],
                    **TASK_PARAMS
                )
                
                output = completion.choices[0].message.content.strip()
                print(f"Kimi 输出: {output[:100]}...")
                
                # 三层解析
                try:
                    json_match = re.search(r"\{[\s\S]*?\}", output, re.DOTALL)
                    json_str = json_match.group(0) if json_match else output
                    json_str = re.sub(r"```.*?```", "", json_str, flags=re.DOTALL)
                    pred = json.loads(json_str)
                    recommendations = pred.get("recommendations", [])
                except:
                    try:
                        pred = ast.literal_eval(json_str)
                        recommendations = pred.get("recommendations", [])
                    except:
                        list_match = re.search(r"  $ [\s\S]*? $  ", output, re.DOTALL)
                        if list_match:
                            recommendations = ast.literal_eval(list_match.group(0))
                        else:
                            recommendations = []
                
                recommendations = normalize_labels(recommendations)
                success = True
                print(f"解析成功: {recommendations}")
                break
                
            except Exception as e:
                error_msg = str(e)[:200]
                if "429" in error_msg or "rate limit" in error_msg.lower():
                    wait = (attempt + 1) * 8
                    print(f"限流，等待 {wait} 秒...")
                    time.sleep(wait)
                elif "401" in error_msg or "unauthorized" in error_msg.lower():
                    print("API Key 错误")
                    break
                elif "404" in error_msg or "not found" in error_msg.lower():
                    print("模型或URL错误")
                    break
                else:
                    print(f"错误 [{attempt+1}]: {error_msg}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(3)
        
        results.append(recommendations if success else [])
        raw_outputs.append(output if success else "")
        time.sleep(60 / REQUESTS_PER_MINUTE)
    
    # 保存结果
    result_df = pd.DataFrame({
        "original_text": df.iloc[:, 0].tolist(),
        "cleaned_text": cleaned_texts,
        "ground_truth": ground_truths,
        "recommendations": results,
        "raw_output": raw_outputs,
        "temperature": TASK_PARAMS["temperature"],
        "seed": TASK_PARAMS["seed"],
        "experiment_round": round_num,
        "sample_type": "baseline_无参考样本"
    })
    result_df.to_excel(OUTPUT_PATH, index=False)
    print(f"\n✅ 结果已保存至: {OUTPUT_PATH}")
    
    # 计算指标（含 Coverage + Gini）
    all_labels = set(chain(*ground_truths, *results))
    metrics = None
    if all_labels:
        metrics = compute_multilabel_metrics(ground_truths, results, all_labels)
        # 保存单次实验的指标
        single_metrics_path = os.path.join(RESULTS_DIR, f"评估指标_第{round_num}次_{EXPERIMENT_NAME}.xlsx")
        pd.DataFrame([metrics]).to_excel(single_metrics_path, index=False)
        print(f"✅ 第 {round_num} 次实验指标已保存至: {single_metrics_path}")
    
    return metrics

# ================== 【计算平均值和方差】==================
def calculate_mean_and_variance(metrics_list):
    """计算多次实验指标的平均值和方差"""
    if not metrics_list or len(metrics_list) == 0:
        return None
    
    metric_names = ['hamming_loss', 'jaccard_index', 'micro_f1', 'coverage', 'gini_coefficient']
    summary = {}
    
    for metric_name in metric_names:
        values = [m[metric_name] for m in metrics_list if m and metric_name in m]
        if values:
            summary[f"{metric_name}_mean"] = np.mean(values)
            summary[f"{metric_name}_std"] = np.std(values, ddof=1) if len(values) > 1 else 0.0
            summary[f"{metric_name}_var"] = np.var(values, ddof=1) if len(values) > 1 else 0.0
    
    # 添加每次实验的详细数据
    for i, metrics in enumerate(metrics_list):
        if metrics:
            for metric_name in metric_names:
                if metric_name in metrics:
                    summary[f"{metric_name}_round{i+1}"] = metrics[metric_name]
    
    return summary

# ================== 【主函数】==================
def main():
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    print(f"✅ 元信息已保存至: {META_INFO_PATH}")
    
    # 运行多次重复实验
    all_metrics = []
    successful_rounds = 0
    
    for round_num in range(1, NUM_REPEATS + 1):
        print(f"\n{'#'*80}")
        print(f"开始第 {round_num}/{NUM_REPEATS} 次实验")
        print(f"{'#'*80}")
        
        metrics = run_single_experiment(round_num)
        if metrics:
            all_metrics.append(metrics)
            successful_rounds += 1
            print(f"\n第 {round_num} 次实验完成，指标:")
            print(f"  - Hamming Loss:     {metrics['hamming_loss']:.4f}")
            print(f"  - Jaccard Index:    {metrics['jaccard_index']:.4f}")
            print(f"  - Micro-F1:         {metrics['micro_f1']:.4f}")
            print(f"  - Coverage:         {metrics['coverage']:.4f}")
            print(f"  - Gini Coefficient: {metrics['gini_coefficient']:.4f}")
        else:
            print(f"\n⚠️ 第 {round_num} 次实验失败，未获得指标")
    
    # 计算平均值和方差
    summary_metrics = calculate_mean_and_variance(all_metrics)
    
    if summary_metrics:
        # 保存汇总结果（包含平均值和方差）
        summary_df = pd.DataFrame([summary_metrics])
        summary_df.to_excel(METRICS_SUMMARY_PATH, index=False)
        print(f"\n✅ 汇总指标（平均值和方差）已保存至: {METRICS_SUMMARY_PATH}")
    
    EXPERIMENT_META.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "successful_repeats": successful_rounds,
        "experiment_type": "baseline 模板（无参考样本，3次重复实验）",
        "all_metrics": all_metrics,
        "summary_metrics": summary_metrics
    })
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    
    print(f"\n{'='*80}")
    print(f"{EXPERIMENT_NAME} 完成！")
    print(f"{'='*80}")
    print(f"成功完成 {successful_rounds}/{NUM_REPEATS} 次实验")
    
    if summary_metrics:
        print(f"\n汇总评估指标（平均值 ± 标准差）:")
        print(f"  - Hamming Loss:     {summary_metrics.get('hamming_loss_mean', 0):.4f} ± {summary_metrics.get('hamming_loss_std', 0):.4f}")
        print(f"  - Jaccard Index:    {summary_metrics.get('jaccard_index_mean', 0):.4f} ± {summary_metrics.get('jaccard_index_std', 0):.4f}")
        print(f"  - Micro-F1:         {summary_metrics.get('micro_f1_mean', 0):.4f} ± {summary_metrics.get('micro_f1_std', 0):.4f}")
        print(f"  - Coverage:         {summary_metrics.get('coverage_mean', 0):.4f} ± {summary_metrics.get('coverage_std', 0):.4f}")
        print(f"  - Gini Coefficient: {summary_metrics.get('gini_coefficient_mean', 0):.4f} ± {summary_metrics.get('gini_coefficient_std', 0):.4f}")
        
        print(f"\n方差信息:")
        print(f"  - Hamming Loss 方差:     {summary_metrics.get('hamming_loss_var', 0):.6f}")
        print(f"  - Jaccard Index 方差:    {summary_metrics.get('jaccard_index_var', 0):.6f}")
        print(f"  - Micro-F1 方差:         {summary_metrics.get('micro_f1_var', 0):.6f}")
        print(f"  - Coverage 方差:         {summary_metrics.get('coverage_var', 0):.6f}")
        print(f"  - Gini Coefficient 方差: {summary_metrics.get('gini_coefficient_var', 0):.6f}")
    
    print(f"\n  - 汇总指标: {METRICS_SUMMARY_PATH}")
    print(f"  - 元信息: {META_INFO_PATH}")
    print(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 程序执行失败: {str(e)}")
        exit(1)