"""
志愿服务推荐推理脚本 - 豆包 Doubao（火山引擎方舟）
仿照 recommend_volunteer_deepseek.py，仅将模型与 API 换为 doubao-1.5-pro-32k，其余逻辑一致。
使用前请在火山方舟控制台创建 API Key，并将 model 改为你的「推理接入点 ID」（ep-xxx）。
"""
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
import ast

# ================== 【核心配置】==================
# 火山引擎方舟 API Key（在 https://console.volcengine.com/ark 创建）
API_KEY = __import__("os").environ["ARK_API_KEY"]
# 方舟 API 基础地址
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
# Responses API 端点
RESPONSES_API_URL = f"{BASE_URL}/responses"
# 模型：doubao-seed-1-6-flash-250828（推荐，推理速度快，支持结构化输出）
# 若使用方舟「推理接入点」，请改为控制台中的接入点 ID，如 "ep-20240619083846-xxxx"
MODEL = "doubao-seed-1-6-flash-250828"
# 模型限流：30000 RPM, 5000000 TPM
# 设置为每分钟500次请求（速度优化，但仍远低于30000的限流，仅使用1.67%）
REQUESTS_PER_MINUTE = 500  # 从100增加到500，大幅提高处理速度，每次请求间隔约0.12秒

TASK_PARAMS = {
    "temperature": 0.3,  # 设置为0.3，增加输出的多样性
    "top_p": 0.95,
    "max_tokens": 4096,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": 42
}

MAX_RETRIES = 3
TIMEOUT = 120  # 增加超时时间到120秒，因为模型推理可能需要较长时间
EXPERIMENT_NAME = "Doubao_志愿服务推荐_RandomFewshot模板_T0.3_3次"  # Random Fewshot 模板实验（规则+随机样本，温度0.3，重复3次）
REPEAT_TIMES = 3  # 重复运行3次

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
PROMPT_PATH = os.path.join(script_dir, "prompt_template_random_fewshot.txt")
OUTPUT_DIR = os.path.join(script_dir, "实验结果")
OUTPUT_PREFIX = "志愿推荐预测结果_基于描述语句-doubao_RandomFewshot_第{}次.xlsx"
META_INFO_PATH = os.path.join(OUTPUT_DIR, f"实验元信息_{EXPERIMENT_NAME}.json")
METRICS_SUMMARY_PATH = os.path.join(OUTPUT_DIR, f"评估指标_汇总_{EXPERIMENT_NAME}.xlsx")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

EXPERIMENT_META = {
    "model_name": MODEL,
    "api_url": BASE_URL,
    "task_type": "单轮独立志愿服务推荐（Representative Fewshot 模板）",
    "model_params": TASK_PARAMS,
    "seed": TASK_PARAMS["seed"],
    "repeat_times": REPEAT_TIMES,
    "prompt_type": "Random Fewshot 模板（规则+随机样本）",
    "prompt_file": os.path.basename(PROMPT_PATH),
    "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "python_version": os.popen("python --version").read().strip() if os.name != 'nt' else "Windows Python",
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "requests_version": requests.__version__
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
    print(f"开始 Doubao Random Fewshot 模板实验 第 {repeat_idx + 1}/{REPEAT_TIMES} 次")
    print(f"{'='*80}")

    try:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            base_prompt = f.read().strip()
        print(f"✓ 成功加载 Random Fewshot 模板: {PROMPT_PATH}")
    except Exception as e:
        raise FileNotFoundError(f"无法加载提示词模板 {PROMPT_PATH}: {e}")

    try:
        df = pd.read_excel(DATA_PATH)
        df = df.iloc[:, 0].dropna().to_frame()
        total_samples = len(df)
        print(f"✓ 加载 {total_samples} 条数据")
    except Exception as e:
        raise FileNotFoundError(f"加载数据失败: {e}")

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
                # 使用火山引擎 Responses API 调用（按照官方文档格式）
                # 注意：Responses API 可能不支持 max_tokens、temperature、top_p 等参数
                # 先使用最基本的格式，只包含 model 和 input
                payload = {
                    "model": MODEL,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": full_prompt
                                }
                            ]
                        }
                    ]
                }
                
                # 尝试添加 temperature 参数（如果 API 支持）
                # 如果返回参数错误，可以注释掉这两行
                payload["temperature"] = TASK_PARAMS.get("temperature", 0.3)
                # payload["top_p"] = TASK_PARAMS.get("top_p", 0.95)

                headers = {
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                }

                # 使用 requests.Session 提高连接稳定性
                try:
                    from requests.adapters import HTTPAdapter
                    from urllib3.util.retry import Retry
                    
                    session = requests.Session()
                    # 配置重试适配器
                    retry_strategy = Retry(
                        total=2,  # 最多重试2次
                        backoff_factor=1,  # 重试间隔
                        status_forcelist=[429, 500, 502, 503, 504],
                        allowed_methods=["POST"]
                    )
                    adapter = HTTPAdapter(max_retries=retry_strategy)
                    session.mount("https://", adapter)
                    
                    response = session.post(
                        RESPONSES_API_URL,
                        json=payload,
                        headers=headers,
                        timeout=TIMEOUT
                    )
                except ImportError:
                    # 如果导入失败，使用普通请求
                    response = requests.post(
                        RESPONSES_API_URL,
                        json=payload,
                        headers=headers,
                        timeout=TIMEOUT
                    )

                if response.status_code == 200:
                    result_json = response.json()
                    # Responses API 常见返回格式：
                    # {"output": [{"type": "output_text", "text": "{ \"recommendations\": [...] }"}]}
                    output_raw = result_json.get("output", "")

                    # 1）统一提取为纯文本字符串 output_text
                    output_text = ""
                    if isinstance(output_raw, list):
                        # 如果是列表，直接提取 text 字段
                        for item in output_raw:
                            if isinstance(item, dict):
                                if "text" in item:
                                    output_text += str(item["text"])
                                elif "content" in item:
                                    output_text += str(item["content"])
                    elif isinstance(output_raw, str):
                        # 如果是字符串，检查是否是列表的字符串表示
                        output_text = output_raw.strip()
                        # 如果看起来像列表的字符串表示（Python格式），先解析再提取
                        if output_text.startswith("[") and ("'" in output_text or '"' in output_text):
                            try:
                                # 使用 ast.literal_eval 安全解析 Python 字面量
                                parsed_list = ast.literal_eval(output_text)
                                if isinstance(parsed_list, list):
                                    # 重新提取文本
                                    output_text = ""
                                    for item in parsed_list:
                                        if isinstance(item, dict):
                                            if "text" in item:
                                                output_text += str(item["text"])
                                            elif "content" in item:
                                                output_text += str(item["content"])
                            except Exception as e:
                                # 如果解析失败，尝试用正则直接从字符串中提取 JSON
                                json_match = re.search(r"\{[\s\S]*?\}", output_text, re.DOTALL)
                                if json_match:
                                    output_text = json_match.group(0).strip()
                    elif output_raw is not None:
                        # 其他类型，先转换为字符串
                        output_str = str(output_raw).strip()
                        # 检查是否是列表的字符串表示
                        if output_str.startswith("[") and ("'" in output_str or '"' in output_str):
                            try:
                                parsed_list = ast.literal_eval(output_str)
                                if isinstance(parsed_list, list):
                                    output_text = ""
                                    for item in parsed_list:
                                        if isinstance(item, dict):
                                            if "text" in item:
                                                output_text += str(item["text"])
                                            elif "content" in item:
                                                output_text += str(item["content"])
                            except:
                                # 如果解析失败，尝试用正则提取 JSON
                                json_match = re.search(r"\{[\s\S]*?\}", output_str, re.DOTALL)
                                if json_match:
                                    output_text = json_match.group(0).strip()
                                else:
                                    output_text = output_str
                        else:
                            output_text = output_str

                    output_text = output_text.strip()

                    # 兼容其他可能的返回格式（如 chat.completions 风格）
                    if not output_text and "choices" in result_json:
                        choice = result_json["choices"][0]
                        msg_content = choice.get("message", {}).get("content", "")
                        if isinstance(msg_content, str):
                            output_text = msg_content.strip()
                        elif isinstance(msg_content, list):
                            output_text = "".join(
                                str(part.get("text", "")) for part in msg_content if isinstance(part, dict)
                            ).strip()

                    # 强制检查：如果 output_text 仍然是列表的字符串表示，强制解析并提取
                    if output_text and output_text.startswith("[") and ("'type'" in output_text or '"type"' in output_text):
                        try:
                            parsed_list = ast.literal_eval(output_text)
                            if isinstance(parsed_list, list):
                                # 重新提取文本
                                output_text = ""
                                for item in parsed_list:
                                    if isinstance(item, dict):
                                        if "text" in item:
                                            output_text += str(item["text"])
                                        elif "content" in item:
                                            output_text += str(item["content"])
                                output_text = output_text.strip()
                        except Exception as e:
                            # 如果解析失败，尝试用正则直接从字符串中提取 JSON
                            json_match = re.search(r"\{[\s\S]*?\}", output_text, re.DOTALL)
                            if json_match:
                                output_text = json_match.group(0).strip()

                    if output_text:
                        print(f"Doubao 输出: {output_text[:200]}...")

                        # 2）从文本中解析 JSON
                        recommendations = []
                        try:
                            # 先尝试整体解析
                            pred = json.loads(output_text)
                            if isinstance(pred, dict):
                                recs = pred.get("recommendations", [])
                                if isinstance(recs, list) and recs:
                                    recommendations = normalize_labels(recs)
                                    success = True
                                    print(f"✓ 直接解析成功: {recommendations}")
                                    break
                        except Exception as e1:
                            # 如果直接解析失败，用正则提取第一个 {...} 片段再解析
                            try:
                                json_match = re.search(r"\{[\s\S]*?\}", output_text, re.DOTALL)
                                if json_match:
                                    json_str = json_match.group(0)
                                    json_str = re.sub(r"```.*?```", "", json_str, flags=re.DOTALL).strip()
                                    pred = json.loads(json_str)
                                    if isinstance(pred, dict):
                                        recs = pred.get("recommendations", [])
                                        if isinstance(recs, list) and recs:
                                            recommendations = normalize_labels(recs)
                                            success = True
                                            print(f"✓ 正则提取后解析成功: {recommendations}")
                                            break
                            except Exception as e2:
                                print(f"⚠ JSON 解析失败: 直接解析错误={str(e1)[:50]}, 正则提取后解析错误={str(e2)[:50]}")

                        if not recommendations:
                            print(f"⚠ 未能解析出推荐结果")
                    else:
                        print(f"响应输出为空")
                        if attempt < MAX_RETRIES - 1:
                            time.sleep(3)

                elif response.status_code == 429:
                    wait_time = (attempt + 1) * 8
                    print(f"限流，等待 {wait_time} 秒...")
                    time.sleep(wait_time)
                elif response.status_code == 401:
                    print(f"鉴权失败，请检查 API Key。响应: {response.text[:200]}")
                    break
                else:
                    print(f"请求失败 [{attempt+1}/{MAX_RETRIES}]: {response.status_code} {response.text[:200]}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(3)

            except Exception as e:
                error_str = str(e)[:200]
                print(f"错误 [{attempt+1}/{MAX_RETRIES}]: {error_str}")
                # 检查是否是鉴权错误
                if "401" in error_str or "unauthorized" in error_str.lower() or "鉴权" in error_str or "api key" in error_str.lower():
                    print("鉴权失败，请检查 API Key")
                    break
                elif "429" in error_str or "rate limit" in error_str.lower():
                    wait_time = (attempt + 1) * 8
                    print(f"请求频率过高，等待 {wait_time} 秒...")
                    time.sleep(wait_time)
                elif "timeout" in error_str.lower() or "timed out" in error_str.lower() or "Read timed out" in error_str:
                    # 超时错误，增加等待时间后重试
                    wait_time = (attempt + 1) * 5
                    print(f"请求超时，等待 {wait_time} 秒后重试...")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(wait_time)
                    else:
                        print("超时重试次数已用完")
                elif "ssl" in error_str.lower() or "SSLError" in error_str or "EOF" in error_str or "connection" in error_str.lower():
                    # SSL/连接错误，等待更长时间后重试
                    wait_time = (attempt + 1) * 10
                    print(f"SSL/连接错误，等待 {wait_time} 秒后重试...")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(wait_time)
                    else:
                        print("连接重试次数已用完，跳过此条记录")
                        # 对于连接错误，跳过这条记录继续处理下一条
                        recommendations = []
                        output = ""
                        success = False
                        break
                elif attempt < MAX_RETRIES - 1:
                    wait_time = (attempt + 1) * 3
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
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

    result_df = pd.DataFrame({
        "original_text": df.iloc[:, 0].tolist(),
        "cleaned_text": cleaned_texts,
        "ground_truth": ground_truths,
        "recommendations": results,
        "raw_output": raw_outputs,
        "temperature": TASK_PARAMS["temperature"],
        "seed": TASK_PARAMS["seed"],
        "experiment_round": repeat_idx + 1,
        "sample_type": "Random Fewshot 模板"
    })
    result_df.to_excel(output_filename, index=False)
    print(f"\n✓ 结果保存至: {output_filename}")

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
            print(f"\n{'='*80}")
            print(f"开始第 {repeat_idx + 1}/{REPEAT_TIMES} 次实验")
            print(f"{'='*80}")
            metrics = run_single_experiment(repeat_idx)
            if metrics:
                metrics_list.append(metrics)
                print(f"✓ 第 {repeat_idx + 1} 次实验完成")
            else:
                print(f"⚠ 第 {repeat_idx + 1} 次实验未返回指标")
        except Exception as e:
            print(f"\n❌ 第 {repeat_idx + 1} 次实验失败: {str(e)}")
            continue

    if metrics_list:
        # 汇总所有实验的指标
        summary_data = []
        for idx, m in enumerate(metrics_list):
            summary_data.append({
                "实验轮次": idx + 1,
                "hamming_loss": m["hamming_loss"],
                "jaccard_index": m["jaccard_index"],
                "micro_f1": m["micro_f1"],
                "coverage": m["coverage"],
                "gini_coefficient": m["gini_coefficient"]
            })
        
        # 计算平均值和标准差（方差）
        if len(metrics_list) > 1:
            # 平均值
            avg_metrics = {
                "实验轮次": "平均值",
                "hamming_loss": np.mean([m["hamming_loss"] for m in metrics_list]),
                "jaccard_index": np.mean([m["jaccard_index"] for m in metrics_list]),
                "micro_f1": np.mean([m["micro_f1"] for m in metrics_list]),
                "coverage": np.mean([m["coverage"] for m in metrics_list]),
                "gini_coefficient": np.mean([m["gini_coefficient"] for m in metrics_list])
            }
            summary_data.append(avg_metrics)
            
            # 标准差（方差的平方根）
            std_metrics = {
                "实验轮次": "标准差",
                "hamming_loss": np.std([m["hamming_loss"] for m in metrics_list], ddof=1),  # 样本标准差
                "jaccard_index": np.std([m["jaccard_index"] for m in metrics_list], ddof=1),
                "micro_f1": np.std([m["micro_f1"] for m in metrics_list], ddof=1),
                "coverage": np.std([m["coverage"] for m in metrics_list], ddof=1),
                "gini_coefficient": np.std([m["gini_coefficient"] for m in metrics_list], ddof=1)
            }
            summary_data.append(std_metrics)
            
            # 方差（标准差的平方）
            var_metrics = {
                "实验轮次": "方差",
                "hamming_loss": np.var([m["hamming_loss"] for m in metrics_list], ddof=1),  # 样本方差
                "jaccard_index": np.var([m["jaccard_index"] for m in metrics_list], ddof=1),
                "micro_f1": np.var([m["micro_f1"] for m in metrics_list], ddof=1),
                "coverage": np.var([m["coverage"] for m in metrics_list], ddof=1),
                "gini_coefficient": np.var([m["gini_coefficient"] for m in metrics_list], ddof=1)
            }
            summary_data.append(var_metrics)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(METRICS_SUMMARY_PATH, index=False)
        print(f"\n✅ 汇总指标已保存至: {METRICS_SUMMARY_PATH}")

    EXPERIMENT_META.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "successful_repeats": len(metrics_list),
        "experiment_type": "Random Fewshot 模板（prompt_template_random_fewshot.txt）"
    })
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(EXPERIMENT_META, f, ensure_ascii=False, indent=4)

    print(f"\n{'='*80}")
    print(f"{EXPERIMENT_NAME} 完成！")
    print(f"{'='*80}")
    if metrics_list:
        if len(metrics_list) > 1:
            # 显示平均值和标准差
            avg_hamming = np.mean([m['hamming_loss'] for m in metrics_list])
            avg_jaccard = np.mean([m['jaccard_index'] for m in metrics_list])
            avg_f1 = np.mean([m['micro_f1'] for m in metrics_list])
            avg_coverage = np.mean([m['coverage'] for m in metrics_list])
            avg_gini = np.mean([m['gini_coefficient'] for m in metrics_list])
            
            std_hamming = np.std([m['hamming_loss'] for m in metrics_list], ddof=1)
            std_jaccard = np.std([m['jaccard_index'] for m in metrics_list], ddof=1)
            std_f1 = np.std([m['micro_f1'] for m in metrics_list], ddof=1)
            std_coverage = np.std([m['coverage'] for m in metrics_list], ddof=1)
            std_gini = np.std([m['gini_coefficient'] for m in metrics_list], ddof=1)
            
            print(f"评估指标（{len(metrics_list)}次实验的统计结果）:")
            print(f"  - Hamming Loss:     {avg_hamming:.4f} ± {std_hamming:.4f} (平均值 ± 标准差)")
            print(f"  - Jaccard Index:    {avg_jaccard:.4f} ± {std_jaccard:.4f}")
            print(f"  - Micro-F1:         {avg_f1:.4f} ± {std_f1:.4f}")
            print(f"  - Coverage:         {avg_coverage:.4f} ± {std_coverage:.4f}")
            print(f"  - Gini Coefficient:  {avg_gini:.4f} ± {std_gini:.4f}")
        else:
            # 只有一次实验，显示单次结果
            m = metrics_list[0]
            print(f"评估指标:")
            print(f"  - Hamming Loss:     {m['hamming_loss']:.4f}")
            print(f"  - Jaccard Index:    {m['jaccard_index']:.4f}")
            print(f"  - Micro-F1:         {m['micro_f1']:.4f}")
            print(f"  - Coverage:         {m['coverage']:.4f}")
            print(f"  - Gini Coefficient: {m['gini_coefficient']:.4f}")
    print(f"  - 元信息: {META_INFO_PATH}")
    print(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 程序执行失败: {str(e)}")
        exit(1)
