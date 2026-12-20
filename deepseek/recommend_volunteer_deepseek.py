import pandas as pd
import json
import re
import time
import os
import requests
from datetime import datetime
from sklearn.metrics import f1_score, hamming_loss
from itertools import chain
import numpy as np

# ================== 【核心配置】==================
API_KEY = __import__("os").environ["DEEPSEEK_API_KEY"]
BASE_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"#deepseek-reasoner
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
EXPERIMENT_NAME = "DeepSeek_志愿服务推荐_基线_重复3次"  # ← 基线模板，重复3次
REPEAT_TIMES = 3  # 重复运行3次，汇总均值和方差

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
# 提示词模板与脚本同目录
PROMPT_PATH = os.path.join(script_dir, "prompt_template_baseline.txt")  # ← 基线模板
# 运行结果统一保存到此文件夹（脚本同目录下）
OUTPUT_DIR = os.path.join(script_dir, "实验结果")
OUTPUT_PREFIX = "志愿推荐预测结果_基于描述语句-deepseek_基线_第{}次.xlsx"
META_INFO_PATH = os.path.join(OUTPUT_DIR, f"实验元信息_{EXPERIMENT_NAME}.json")
METRICS_SUMMARY_PATH = os.path.join(OUTPUT_DIR, f"评估指标_汇总_方差_{EXPERIMENT_NAME}.xlsx")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

EXPERIMENT_META = {
    "model_name": MODEL,
    "api_url": BASE_URL,
    "task_type": "单轮独立志愿服务推荐（基线）",
    "model_params": TASK_PARAMS,
    "seed": TASK_PARAMS["seed"],
    "repeat_times": REPEAT_TIMES,
    "prompt_type": "基线模板",
    "prompt_file": os.path.basename(PROMPT_PATH),
    "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "python_version": os.popen("python --version").read().strip() if os.name != 'nt' else "Windows Python",
    "requests_version": requests.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__
}

# ================== 【新增指标函数】==================
def calculate_coverage(y_pred, n_types=7):
    if len(y_pred.shape) != 2:
        return 0.0
    y_pred_int = y_pred.astype(int)
    covered_types = np.sum(np.sum(y_pred_int, axis=0) > 0)
    return covered_types / n_types

def calculate_gini(y_pred):
    if len(y_pred.shape) != 2:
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

# ================== 【工具函数】==================
def clean_user_text(text):
    cleaned = re.sub(r"想参与志愿服务类型为：[^，。]*[，。]?", "", text)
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
    match = re.search(r"想参与志愿服务类型为：([^，。；\n]+)", str(text))
    if match:
        types = match.group(1).strip()
        return [t.strip() for t in re.split(r"[、，;；]", types) if t.strip()]
    return []

def jaccard_index(y_true_list, y_pred_list):
    scores = []
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        inter = set(y_true) & set(y_pred)
        union = set(y_true) | set(y_pred)
        jaccard = len(inter) / len(union) if len(union) > 0 else 1.0
        scores.append(jaccard)
    return np.mean(scores)

def calculate_metrics_variance(metrics_list):
    """根据多轮实验的指标列表，计算各指标的均值和方差（样本方差 ddof=1）。"""
    if not metrics_list:
        return None
    keys = ["hamming_loss", "jaccard_index", "micro_f1", "coverage", "gini_coefficient"]
    result = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if k in m]
        if vals:
            result[f"{k}_mean"] = float(np.mean(vals))
            result[f"{k}_var"] = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
    return result

def compute_multilabel_metrics(y_true_list, y_pred_list, all_labels):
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
        coverage = calculate_coverage(y_pred_binary, n_types=n_labels)
        gini = calculate_gini(y_pred_binary)
    except Exception as e:
        print(f"计算指标时出错: {e}")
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
            existing_df = pd.read_excel(output_file)
            required_cols = ['original_text', 'recommendations', 'raw_output']
            if all(col in existing_df.columns for col in required_cols):
                for _, row in existing_df.iterrows():
                    original_text = str(row.get('original_text', '')).strip()
                    recommendations = row.get('recommendations', [])
                    raw_output = row.get('raw_output', '')
                    if not original_text:
                        continue
                    if pd.notna(recommendations) and recommendations != [] and recommendations != '':
                        if isinstance(recommendations, str):
                            try:
                                recommendations = eval(recommendations)
                            except:
                                recommendations = []
                        recommendations = normalize_labels(recommendations)
                        if recommendations:
                            existing_results[original_text] = recommendations
                            existing_raw_outputs[original_text] = raw_output if pd.notna(raw_output) else ""
                            processed_texts.add(original_text)
                print(f"✓ 已加载 {len(processed_texts)} 条已处理记录")
            else:
                print("⚠️ 已有结果文件格式不匹配，将重新处理所有记录")
            print("="*80)
        except Exception as e:
            print(f"⚠️ 加载已有结果文件时出错: {str(e)[:200]}")
            print("   将重新处理所有记录")
            print("="*80)
    return existing_results, existing_raw_outputs, processed_texts

# ================== 【单次实验函数】==================
def run_single_experiment(repeat_idx):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename = os.path.join(OUTPUT_DIR, OUTPUT_PREFIX.format(repeat_idx + 1))
    print(f"\n{'='*80}")
    print(f"开始 DeepSeek 基线 实验 第 {repeat_idx + 1}/{REPEAT_TIMES} 次")
    print(f"{'='*80}")
    
    # 加载基线提示词模板
    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            base_prompt = f.read().strip()
        print(f"✓ 成功加载基线模板: {PROMPT_PATH}")
    except Exception as e:
        raise FileNotFoundError(f"无法加载提示词模板 {PROMPT_PATH}: {e}")
    
    # 加载数据
    try:
        df = pd.read_excel(DATA_PATH)
        df = df.iloc[:, 0].dropna().to_frame()
        total_samples = len(df)
        print(f"✓ 加载 {total_samples} 条数据")
    except Exception as e:
        raise FileNotFoundError(f"加载数据失败: {e}")
    
    # 断点续跑
    existing_results, existing_raw_outputs, processed_texts = load_existing_results(output_filename)
    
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
            print(f"\n--- 跳过第 {idx + 1} 行（空文本）---")
            continue
        
        ground_truth = normalize_labels(extract_ground_truth(raw_text))
        ground_truths.append(ground_truth)
        
        if raw_text in processed_texts:
            results.append(existing_results[raw_text])
            raw_outputs.append(existing_raw_outputs[raw_text])
            cleaned_texts.append(clean_user_text(raw_text))
            print(f"\n--- 跳过第 {idx + 1} / {total_samples} 行（已有结果）---")
            continue
        
        user_text = clean_user_text(raw_text)
        cleaned_texts.append(user_text)
        print(f"\n--- 处理第 {idx + 1} / {total_samples} 行 ---")
        print(f"用户输入: {user_text[:100]}...")

        full_prompt = base_prompt.replace("{user_text}", user_text)
        
        recommendations = []
        output = ""
        success = False

        for attempt in range(MAX_RETRIES):
            try:
                payload = {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是专业的志愿服务推荐助手，仅输出JSON格式结果，包含'recommendations'字段（数组类型），数组内为推荐的志愿服务类型，无需额外解释，不要输出任何其他内容。"
                        },
                        {
                            "role": "user",
                            "content": full_prompt
                        }
                    ],
                    **TASK_PARAMS,
                    "stream": False
                }

                headers = {
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                }

                response = requests.post(
                    BASE_URL,
                    json=payload,
                    headers=headers,
                    timeout=TIMEOUT
                )

                if response.status_code == 200:
                    result_json = response.json()
                    output = result_json["choices"][0]["message"]["content"].strip()
                    print(f"DeepSeek 输出: {output[:100]}...")

                    try:
                        json_match = re.search(r"\{[\s\S]*?\}", output, re.DOTALL)
                        json_str = json_match.group(0) if json_match else output
                        json_str = re.sub(r"```.*?```", "", json_str, flags=re.DOTALL)
                        json_str = json_str.strip()
                        pred = json.loads(json_str)
                        recommendations = pred.get("recommendations", [])
                    except:
                        try:
                            pred = eval(json_str)
                            recommendations = pred.get("recommendations", [])
                        except:
                            list_match = re.search(r"    $   [\s\S]*?   $    ", output, re.DOTALL)
                            if list_match:
                                recommendations = eval(list_match.group(0))
                            else:
                                recommendations = []
                    
                    recommendations = normalize_labels(recommendations)
                    success = True
                    print(f"解析成功: {recommendations}")
                    break

                elif response.status_code == 429:
                    wait_time = (attempt + 1) * 8
                    print(f"限流，等待 {wait_time} 秒...")
                    time.sleep(wait_time)
                elif response.status_code == 401:
                    print("鉴权失败，请检查 API Key")
                    break
                else:
                    print(f"请求失败 [{attempt+1}/{MAX_RETRIES}]: {response.status_code}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(3)

            except Exception as e:
                error_str = str(e)[:200]
                print(f"错误 [{attempt+1}/{MAX_RETRIES}]: {error_str}")
                if "429" in error_str or "rate limit" in error_str.lower():
                    wait_time = (attempt + 1) * 8
                    print(f"请求频率过高，等待 {wait_time} 秒...")
                    time.sleep(wait_time)
                elif attempt < MAX_RETRIES - 1:
                    time.sleep(3)
                else:
                    print("所有重试均失败")
                continue

        if success:
            results.append(recommendations)
            raw_outputs.append(output)
        else:
            results.append([])
            raw_outputs.append("")
        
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
        "experiment_round": repeat_idx + 1,
        "sample_type": "基线"
    })
    result_df.to_excel(output_filename, index=False)
    print(f"\n✓ 结果保存至: {output_filename}")
    
    # 计算指标
    all_labels = set(chain(*ground_truths, *results))
    metrics = None
    if len(all_labels) > 0:
        metrics = compute_multilabel_metrics(ground_truths, results, all_labels)
        metrics_path = os.path.join(OUTPUT_DIR, f"评估指标_{EXPERIMENT_NAME}_第{repeat_idx+1}次.xlsx")
        pd.DataFrame([metrics]).to_excel(metrics_path, index=False)
        print(f"✓ 指标保存至: {metrics_path}")
    
    return metrics

# ================== 【主函数】==================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    print(f"✅ 元信息已保存至: {META_INFO_PATH}")
    
    metrics_list = []
    for repeat_idx in range(REPEAT_TIMES):
        try:
            metrics = run_single_experiment(repeat_idx)
            if metrics:
                metrics_list.append(metrics)
            if repeat_idx < REPEAT_TIMES - 1:
                print(f"\n等待 5 秒后开始第 {repeat_idx + 2} 次实验...")
                time.sleep(5)
        except Exception as e:
            print(f"\n❌ 第 {repeat_idx + 1} 次实验失败: {str(e)}")
    
    # 保存各轮次原始指标（可选，便于核对）
    if metrics_list:
        raw_summary_path = os.path.join(OUTPUT_DIR, f"评估指标_各轮次_{EXPERIMENT_NAME}.xlsx")
        pd.DataFrame(metrics_list).to_excel(raw_summary_path, index=False)
        print(f"\n✅ 各轮次原始指标已保存至: {raw_summary_path}")
    
    # 计算均值和方差并保存汇总
    if metrics_list:
        var_summary = calculate_metrics_variance(metrics_list)
        if var_summary:
            summary_df = pd.DataFrame([var_summary])
            summary_df.to_excel(METRICS_SUMMARY_PATH, index=False)
            print(f"\n✅ 汇总指标（均值与方差）已保存至: {METRICS_SUMMARY_PATH}")
    
    EXPERIMENT_META.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "successful_repeats": len(metrics_list),
        "experiment_type": "基线（prompt_template_baseline.txt）"
    })
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)
    
    # 打印结果（均值 ± 方差）
    print(f"\n{'='*80}")
    print(f"{EXPERIMENT_NAME} 完成！")
    print(f"{'='*80}")
    if metrics_list:
        var_summary = calculate_metrics_variance(metrics_list)
        if var_summary:
            print(f"评估指标（均值 ± 方差，共 {len(metrics_list)} 次）:")
            print(f"  - Hamming Loss:     {var_summary['hamming_loss_mean']:.4f} ± {np.sqrt(var_summary['hamming_loss_var']):.4f}")
            print(f"  - Jaccard Index:    {var_summary['jaccard_index_mean']:.4f} ± {np.sqrt(var_summary['jaccard_index_var']):.4f}")
            print(f"  - Micro-F1:         {var_summary['micro_f1_mean']:.4f} ± {np.sqrt(var_summary['micro_f1_var']):.4f}")
            print(f"  - Coverage:         {var_summary['coverage_mean']:.4f} ± {np.sqrt(var_summary['coverage_var']):.4f}")
            print(f"  - Gini Coefficient: {var_summary['gini_coefficient_mean']:.4f} ± {np.sqrt(var_summary['gini_coefficient_var']):.4f}")
    print(f"  - 元信息: {META_INFO_PATH}")
    print(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 程序执行失败: {str(e)}")
        exit(1)