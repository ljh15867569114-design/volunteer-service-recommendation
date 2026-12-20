import pandas as pd
import numpy as np
import json
import re
import time
import os
import ast
from datetime import datetime
from sklearn.metrics import f1_score, hamming_loss
from itertools import chain
import openai
from openai import OpenAI

# ================== 【核心配置：GLM-4.7 + basic模板 + 1次实验】==================
MODEL_API_KEY = __import__("os").environ["GLM_API_KEY"]
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "glm-4.7"

TASK_PARAMS = {
    "temperature": 0.3,
    "top_p": 0.95,
    "max_tokens": 4096,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0
}
SEED = 42

# 关键修改：运行1次，使用basic模板
REPEAT_TIMES = 1
REQUESTS_PER_MINUTE = 5
MAX_RETRIES = 3
TIMEOUT = 60
EXPERIMENT_NAME = "GLM-4.7_志愿服务推荐_basic_1次"  # ← 明确是basic模板

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
PROMPT_PATH = os.path.join(script_dir, "prompt_template_basic.txt")  # ← basic模板
OUTPUT_PATH = os.path.join(script_dir, f"志愿推荐预测结果_GLM4.7_basic_第1次.xlsx")
META_INFO_PATH = os.path.join(script_dir, f"实验元信息_{EXPERIMENT_NAME}.json")
METRICS_SUMMARY_PATH = os.path.join(script_dir, f"评估指标_汇总_{EXPERIMENT_NAME}.xlsx")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

EXPERIMENT_META = {
    "model_name": MODEL_NAME,
    "base_url": BASE_URL,
    "task_type": "单轮独立志愿服务推荐（basic模板）",
    "model_params": TASK_PARAMS,
    "seed": SEED,
    "repeat_times": REPEAT_TIMES,
    "prompt_type": "basic模板",
    "prompt_file": os.path.basename(PROMPT_PATH),
    "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "python_version": os.popen("python --version").read().strip() if os.name != 'nt' else "Windows Python",
    "openai_version": openai.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "data_path": DATA_PATH,
    "prompt_path": PROMPT_PATH
}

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

def safe_parse_list(x):
    if not isinstance(x, str) or x.strip() == "":
        return []
    try:
        return ast.literal_eval(x)
    except:
        return []

def normalize_labels(labels):
    if not isinstance(labels, list):
        labels = safe_parse_list(labels)
    normalized = []
    seen = set()
    for lb in labels:
        cleaned = str(lb).strip() if not pd.isna(lb) else ""
        if not cleaned:
            continue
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
    print(f"开始 GLM-4.7 basic模板实验 - 第{round_num}次")
    print(f"{'='*80}")
    
    client = OpenAI(api_key=MODEL_API_KEY, base_url=BASE_URL, timeout=TIMEOUT)
    
    # 加载数据
    df = pd.read_excel(DATA_PATH)
    df = df.iloc[:, 0].dropna().to_frame()
    total_samples = len(df)
    print(f"✓ 加载 {total_samples} 条数据")
    
    # 加载basic prompt 模板
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        base_prompt = f.read().strip()
    print(f"✓ 使用basic模板: {PROMPT_PATH}")
    
    # 每次实验使用不同的输出文件
    output_path = os.path.join(script_dir, f"志愿推荐预测结果_GLM4.7_basic_第{round_num}次.xlsx")
    
    # 断点续跑
    existing_results, existing_raw_outputs, processed_texts = load_existing_results(output_path)
    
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
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": "你是专业的志愿服务推荐助手，仅输出JSON格式结果，包含'recommendations'字段（数组类型），数组内为推荐的志愿服务类型，无需额外解释，不要输出任何其他内容。"},
                        {"role": "user", "content": final_prompt}
                    ],
                    temperature=TASK_PARAMS["temperature"],
                    top_p=TASK_PARAMS["top_p"],
                    max_tokens=TASK_PARAMS["max_tokens"],
                    presence_penalty=TASK_PARAMS["presence_penalty"],
                    frequency_penalty=TASK_PARAMS["frequency_penalty"],
                    seed=SEED,
                    stream=False
                )
                
                output = completion.choices[0].message.content.strip()
                print(f"GLM-4.7 输出: {output[:100]}...")
                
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
                if "429" in error_msg:
                    wait = (attempt + 1) * 10
                    print(f"限流，等待 {wait} 秒...")
                    time.sleep(wait)
                elif "401" in error_msg:
                    print("API Key 错误")
                    break
                elif "404" in error_msg:
                    print("模型或URL错误")
                    break
                else:
                    print(f"错误 [{attempt+1}]: {error_msg}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(5)
        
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
        "seed": SEED,
        "experiment_round": round_num,
        "sample_type": "basic模板"
    })
    result_df.to_excel(output_path, index=False)
    print(f"\n✅ 结果已保存至: {output_path}")
    
    # 计算指标
    all_labels = set(chain(*ground_truths, *results))
    metrics = None
    if all_labels:
        metrics = compute_multilabel_metrics(ground_truths, results, all_labels)
        print(f"✅ 第{round_num}次实验指标计算完成")
    
    return metrics, output_path

# ================== 【计算平均值和方差】==================
def calculate_mean_and_std(metrics_list):
    """计算多次实验指标的平均值和标准差"""
    if not metrics_list or len(metrics_list) == 0:
        return None
    
    # 过滤掉None值
    valid_metrics = [m for m in metrics_list if m is not None]
    if not valid_metrics:
        return None
    
    metric_names = ['hamming_loss', 'jaccard_index', 'micro_f1', 'coverage', 'gini_coefficient']
    summary = {}
    
    for metric_name in metric_names:
        values = [m[metric_name] for m in valid_metrics if metric_name in m]
        if values:
            summary[f"{metric_name}_mean"] = np.mean(values)
            summary[f"{metric_name}_std"] = np.std(values, ddof=1) if len(values) > 1 else 0.0
        else:
            summary[f"{metric_name}_mean"] = 0.0
            summary[f"{metric_name}_std"] = 0.0
    
    return summary

# ================== 【主函数】==================
def main():
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    print(f"✅ 元信息已保存至: {META_INFO_PATH}")
    
    # 运行多次实验
    all_metrics = []
    for round_num in range(1, REPEAT_TIMES + 1):
        metrics, output_path = run_single_experiment(round_num)
        if metrics:
            all_metrics.append(metrics)
            print(f"\n第{round_num}次实验指标:")
            print(f"  - Hamming Loss:     {metrics['hamming_loss']:.4f}")
            print(f"  - Jaccard Index:    {metrics['jaccard_index']:.4f}")
            print(f"  - Micro-F1:         {metrics['micro_f1']:.4f}")
            print(f"  - Coverage:         {metrics['coverage']:.4f}")
            print(f"  - Gini Coefficient: {metrics['gini_coefficient']:.4f}")
    
    # 计算平均值和方差
    summary_metrics = calculate_mean_and_std(all_metrics)
    if summary_metrics:
        # 保存汇总指标（平均值和标准差）
        summary_df = pd.DataFrame([summary_metrics])
        summary_df.to_excel(METRICS_SUMMARY_PATH, index=False)
        print(f"\n✅ 汇总指标（平均值和标准差）已保存至: {METRICS_SUMMARY_PATH}")
    
    EXPERIMENT_META.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "successful_repeats": len(all_metrics),
        "experiment_type": "basic模板"
    })
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    
    print(f"\n{'='*80}")
    print(f"{EXPERIMENT_NAME} 完成！")
    print(f"{'='*80}")
    if summary_metrics:
        print(f"汇总评估指标（平均值 ± 标准差）:")
        print(f"  - Hamming Loss:     {summary_metrics['hamming_loss_mean']:.4f} ± {summary_metrics['hamming_loss_std']:.4f}")
        print(f"  - Jaccard Index:    {summary_metrics['jaccard_index_mean']:.4f} ± {summary_metrics['jaccard_index_std']:.4f}")
        print(f"  - Micro-F1:         {summary_metrics['micro_f1_mean']:.4f} ± {summary_metrics['micro_f1_std']:.4f}")
        print(f"  - Coverage:         {summary_metrics['coverage_mean']:.4f} ± {summary_metrics['coverage_std']:.4f}")
        print(f"  - Gini Coefficient: {summary_metrics['gini_coefficient_mean']:.4f} ± {summary_metrics['gini_coefficient_std']:.4f}")
    print(f"  - 元信息: {META_INFO_PATH}")
    print(f"  - 汇总指标: {METRICS_SUMMARY_PATH}")
    print(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 程序执行失败: {str(e)}")
        exit(1)