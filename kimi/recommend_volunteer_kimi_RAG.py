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
from sklearn.metrics.pairwise import cosine_similarity
from itertools import chain

# ================== 【核心配置：Kimi + RAG 模板 + 3次重复实验】==================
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
NUM_REPEATS = 3
TOP_K = 6  # 检索的训练样本数，与聚类簇数一致
ENCODER_MODEL = "thenlper/gte-large-zh"  # 与论文聚类实验一致
EXPERIMENT_NAME = "Kimi_志愿服务推荐_RAG_3次"

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

# 路径配置
RESULTS_DIR = os.path.join(script_dir, "实验结果_RAG_3次")
DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
PROMPT_PATH = os.path.join(script_dir, "prompt_template_RAG.txt")
TRAIN_DATA_PATH = os.path.join(script_dir, "..", "描述性语句", "train_set_描述性语句.xlsx")
METRICS_SUMMARY_PATH = os.path.join(RESULTS_DIR, f"评估指标_汇总_{EXPERIMENT_NAME}.xlsx")
META_INFO_PATH = os.path.join(RESULTS_DIR, f"实验元信息_{EXPERIMENT_NAME}.json")

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)
    print(f"✓ 创建结果文件夹: {RESULTS_DIR}")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=TIMEOUT)

# ================== 【RAG核心：训练集编码与检索】==================

def clean_user_text(text):
    """去掉标签字段，只保留特征描述"""
    if pd.isna(text):
        return ""
    cleaned = re.sub(r"想参与志愿服务类型为：[^，。]*[，。]?", "", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def extract_ground_truth(text):
    if pd.isna(text):
        return []
    match = re.search(r"想参与志愿服务类型为：([^，。；\n]+)", str(text))
    if match:
        types = match.group(1).strip()
        return [t.strip() for t in re.split(r"[、，;；]", types) if t.strip()]
    return []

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

def load_and_encode_train_data():
    """加载训练集并用 thenlper/gte-large-zh 编码，返回特征文本列表、标签列表和嵌入矩阵"""
    print(f"\n{'='*60}")
    print("加载训练集并进行语义编码...")
    print(f"训练集路径: {TRAIN_DATA_PATH}")

    train_df = pd.read_excel(TRAIN_DATA_PATH, engine="openpyxl")
    train_texts_raw = train_df.iloc[:, 0].dropna().tolist()
    print(f"✓ 训练集共 {len(train_texts_raw)} 条样本")

    # 分离特征文本和标签
    train_features = [clean_user_text(t) for t in train_texts_raw]
    train_labels = [normalize_labels(extract_ground_truth(t)) for t in train_texts_raw]

    # 过滤掉空特征或空标签
    valid = [(f, l) for f, l in zip(train_features, train_labels) if f and l]
    train_features = [v[0] for v in valid]
    train_labels = [v[1] for v in valid]
    print(f"✓ 过滤后有效训练样本: {len(train_features)} 条")

    # 用 sentence_transformers 编码
    from sentence_transformers import SentenceTransformer
    print(f"✓ 加载编码模型: {ENCODER_MODEL}")
    encoder = SentenceTransformer(ENCODER_MODEL)
    train_embeddings = encoder.encode(
        train_features,
        normalize_embeddings=True,  # 归一化后余弦相似度等价于点积，加速计算
        show_progress_bar=True,
        batch_size=32
    )
    print(f"✓ 编码完成，嵌入矩阵形状: {train_embeddings.shape}")
    print(f"{'='*60}\n")

    return train_features, train_labels, train_embeddings, encoder

def retrieve_topk(query_text, encoder, train_features, train_labels, train_embeddings, k=TOP_K):
    """检索与查询文本最相似的 Top-K 训练样本"""
    query_emb = encoder.encode([query_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, train_embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:k]
    return [(train_features[i], train_labels[i], float(sims[i])) for i in top_indices]

def build_rag_prompt(base_prompt, query_text, encoder, train_features, train_labels, train_embeddings):
    """动态填充 RAG 提示词：检索 Top-K 样本并拼入模板"""
    retrieved = retrieve_topk(
        query_text, encoder, train_features, train_labels, train_embeddings
    )
    examples_lines = []
    for i, (feat, labels, sim) in enumerate(retrieved, 1):
        label_str = "、".join(labels) if labels else "无"
        examples_lines.append(
            f"案例{i}：\n用户特征：{feat}\n推荐结果：{label_str}"
        )
    examples_str = "\n\n".join(examples_lines)

    final_prompt = base_prompt.replace("{k}", str(len(retrieved)))
    final_prompt = final_prompt.replace("{examples}", examples_str)
    final_prompt = final_prompt.replace("{user_text}", query_text)
    return final_prompt

# ================== 【评估指标】==================

def calculate_coverage(y_pred):
    if len(y_pred.shape) != 2 or y_pred.size == 0:
        return 0.0
    covered = np.sum(np.sum(y_pred.astype(int), axis=0) > 0)
    return covered / y_pred.shape[1]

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
    return float(np.clip(numerator / denominator, 0.0, 1.0))

def jaccard_index(y_true_list, y_pred_list):
    scores = []
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        y_true = y_true if isinstance(y_true, list) else []
        y_pred = y_pred if isinstance(y_pred, list) else []
        inter = set(y_true) & set(y_pred)
        union = set(y_true) | set(y_pred)
        scores.append(len(inter) / len(union) if union else 1.0)
    return float(np.mean(scores))

def compute_multilabel_metrics(y_true_list, y_pred_list, all_labels):
    if not all_labels:
        return {"hamming_loss": 1.0, "jaccard_index": 0.0, "micro_f1": 0.0,
                "coverage": 0.0, "gini_coefficient": 1.0}
    lb_to_idx = {lb: idx for idx, lb in enumerate(all_labels)}
    n_samples = len(y_true_list)
    n_labels = len(all_labels)
    y_true_bin = np.zeros((n_samples, n_labels))
    y_pred_bin = np.zeros((n_samples, n_labels))
    for i, (yt, yp) in enumerate(zip(y_true_list, y_pred_list)):
        for lb in (yt if isinstance(yt, list) else []):
            if lb in lb_to_idx:
                y_true_bin[i, lb_to_idx[lb]] = 1
        for lb in (yp if isinstance(yp, list) else []):
            if lb in lb_to_idx:
                y_pred_bin[i, lb_to_idx[lb]] = 1
    try:
        return {
            "hamming_loss": float(hamming_loss(y_true_bin, y_pred_bin)),
            "jaccard_index": jaccard_index(y_true_list, y_pred_list),
            "micro_f1": float(f1_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)),
            "coverage": float(calculate_coverage(y_pred_bin)),
            "gini_coefficient": float(calculate_gini(y_pred_bin))
        }
    except Exception as e:
        print(f"指标计算出错: {e}")
        return {"hamming_loss": 1.0, "jaccard_index": 0.0, "micro_f1": 0.0,
                "coverage": 0.0, "gini_coefficient": 1.0}

# ================== 【断点续跑】==================

def load_existing_results(output_file):
    existing_results, existing_raw_outputs, processed_texts = {}, {}, set()
    if os.path.exists(output_file):
        try:
            print("="*80)
            print(f"发现已有结果文件: {output_file}，正在加载...")
            df = pd.read_excel(output_file)
            if all(c in df.columns for c in ['original_text', 'recommendations', 'raw_output']):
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

# ================== 【单次实验】==================

def run_single_experiment(round_num, base_prompt, encoder,
                          train_features, train_labels, train_embeddings):
    print(f"\n{'='*80}")
    print(f"开始 Kimi RAG 实验 - 第 {round_num} 次")
    print(f"{'='*80}")

    OUTPUT_PATH = os.path.join(RESULTS_DIR, f"志愿推荐预测结果_Kimi_RAG_第{round_num}次.xlsx")
    existing_results, existing_raw_outputs, processed_texts = load_existing_results(OUTPUT_PATH)

    df = pd.read_excel(DATA_PATH)
    df = df.iloc[:, 0].dropna().to_frame()
    total_samples = len(df)
    print(f"✓ 加载测试集 {total_samples} 条")

    results, raw_outputs, cleaned_texts, ground_truths = [], [], [], []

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

        # 动态构建 RAG 提示词
        final_prompt = build_rag_prompt(
            base_prompt, user_text, encoder,
            train_features, train_labels, train_embeddings
        )

        print(f"\n--- 处理第 {idx+1}/{total_samples} 行 ---")
        print(f"输入: {user_text[:80]}...")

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
                        list_match = re.search(r"\[[\s\S]*?\]", output, re.DOTALL)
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
        "sample_type": f"RAG_Top{TOP_K}检索"
    })
    result_df.to_excel(OUTPUT_PATH, index=False)
    print(f"\n✅ 结果已保存至: {OUTPUT_PATH}")

    all_labels_set = set(chain(*ground_truths, *results))
    metrics = None
    if all_labels_set:
        metrics = compute_multilabel_metrics(ground_truths, results, list(all_labels_set))
        single_metrics_path = os.path.join(RESULTS_DIR, f"评估指标_第{round_num}次_{EXPERIMENT_NAME}.xlsx")
        pd.DataFrame([metrics]).to_excel(single_metrics_path, index=False)
        print(f"✅ 第 {round_num} 次指标已保存至: {single_metrics_path}")

    return metrics

# ================== 【均值和方差】==================

def calculate_mean_and_variance(metrics_list):
    if not metrics_list:
        return None
    metric_names = ['hamming_loss', 'jaccard_index', 'micro_f1', 'coverage', 'gini_coefficient']
    summary = {}
    for name in metric_names:
        values = [m[name] for m in metrics_list if m and name in m]
        if values:
            summary[f"{name}_mean"] = float(np.mean(values))
            summary[f"{name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summary[f"{name}_var"] = float(np.var(values, ddof=1)) if len(values) > 1 else 0.0
    for i, m in enumerate(metrics_list):
        if m:
            for name in metric_names:
                if name in m:
                    summary[f"{name}_round{i+1}"] = m[name]
    return summary

# ================== 【主函数】==================

def main():
    # 1. 编码训练集（只做一次）
    train_features, train_labels, train_embeddings, encoder = load_and_encode_train_data()

    # 2. 加载提示词模板
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        base_prompt = f.read().strip()
    print(f"✓ 加载提示词模板: {PROMPT_PATH}")

    # 3. 保存元信息
    experiment_meta = {
        "model_name": MODEL,
        "api_url": BASE_URL,
        "task_type": f"RAG推荐（thenlper/gte-large-zh 编码，Top-{TOP_K} 检索）",
        "model_params": TASK_PARAMS,
        "encoder": ENCODER_MODEL,
        "top_k": TOP_K,
        "train_samples": len(train_features),
        "experiment_rounds": NUM_REPEATS,
        "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": DATA_PATH,
        "train_data_path": TRAIN_DATA_PATH,
        "prompt_path": PROMPT_PATH
    }
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(experiment_meta, f, ensure_ascii=False, indent=4)
    print(f"✅ 元信息已保存至: {META_INFO_PATH}")

    # 4. 运行多次实验
    all_metrics = []
    for round_num in range(1, NUM_REPEATS + 1):
        print(f"\n{'#'*80}")
        print(f"第 {round_num}/{NUM_REPEATS} 次实验")
        print(f"{'#'*80}")
        metrics = run_single_experiment(
            round_num, base_prompt, encoder,
            train_features, train_labels, train_embeddings
        )
        if metrics:
            all_metrics.append(metrics)
            print(f"\n第 {round_num} 次指标:")
            print(f"  - Hamming Loss:  {metrics['hamming_loss']:.4f}")
            print(f"  - Jaccard Index: {metrics['jaccard_index']:.4f}")
            print(f"  - Micro-F1:      {metrics['micro_f1']:.4f}")

    # 5. 汇总
    summary_metrics = calculate_mean_and_variance(all_metrics)
    if summary_metrics:
        pd.DataFrame([summary_metrics]).to_excel(METRICS_SUMMARY_PATH, index=False)
        print(f"\n✅ 汇总指标已保存至: {METRICS_SUMMARY_PATH}")

    experiment_meta.update({
        "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "successful_repeats": len(all_metrics),
        "summary_metrics": summary_metrics
    })
    with open(META_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(experiment_meta, f, ensure_ascii=False, indent=4)

    print(f"\n{'='*80}")
    print(f"{EXPERIMENT_NAME} 完成！")
    if summary_metrics:
        print(f"\n汇总评估指标（均值 ± 标准差）:")
        print(f"  - Hamming Loss:  {summary_metrics.get('hamming_loss_mean', 0):.4f} ± {summary_metrics.get('hamming_loss_std', 0):.4f}")
        print(f"  - Jaccard Index: {summary_metrics.get('jaccard_index_mean', 0):.4f} ± {summary_metrics.get('jaccard_index_std', 0):.4f}")
        print(f"  - Micro-F1:      {summary_metrics.get('micro_f1_mean', 0):.4f} ± {summary_metrics.get('micro_f1_std', 0):.4f}")
    print(f"{'='*80}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n❌ 程序执行失败: {str(e)}")
        traceback.print_exc()
        exit(1)
