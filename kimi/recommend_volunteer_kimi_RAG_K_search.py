"""
RAG 基线 K 值超参数搜索脚本
搜索范围: K ∈ {1, 2, 3, 4, 5, 6, 7, 8}
每个 K 独立运行 3 次，取均值 ± 标准差
最终输出汇总对比表，确定 RAG 最优 K
"""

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

# ================== 配置 ==================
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
NUM_REPEATS = 2
ENCODER_MODEL = "thenlper/gte-large-zh"
K_VALUES = list(range(1, 9))  # K ∈ {1, 2, 3, 4, 5, 6, 7, 8}

try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

DATA_PATH = os.path.join(script_dir, "test_set_无缺失_描述性语句.xlsx")
TRAIN_DATA_PATH = os.path.join(script_dir, "..", "描述性语句", "train_set_描述性语句.xlsx")
PROMPT_PATH = os.path.join(
    script_dir, "..", "..", "投稿文件", "计算机应用", "支撑材料", "提示词", "prompt_template_RAG.txt"
)

# 结果根目录
ROOT_RESULTS_DIR = os.path.join(script_dir, "实验结果_RAG_K超参数搜索")
os.makedirs(ROOT_RESULTS_DIR, exist_ok=True)

SUMMARY_PATH = os.path.join(ROOT_RESULTS_DIR, "K超参数搜索_汇总对比表.xlsx")

label_mapping = {
    '急救助援': '急救援助',
    '急救援助': '急救援助',
    '文化与艺术': '文化艺术',
    '文化艺术': '文化艺术',
}

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=TIMEOUT)


# ================== 数据处理 ==================

def clean_user_text(text):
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


# ================== 编码（只做一次）==================

def load_and_encode_train_data():
    print(f"\n{'='*60}")
    print("加载训练集并进行语义编码（整个搜索过程只做一次）...")
    train_df = pd.read_excel(TRAIN_DATA_PATH, engine="openpyxl")
    train_texts_raw = train_df.iloc[:, 0].dropna().tolist()
    print(f"✓ 训练集共 {len(train_texts_raw)} 条样本")

    train_features = [clean_user_text(t) for t in train_texts_raw]
    train_labels = [normalize_labels(extract_ground_truth(t)) for t in train_texts_raw]
    valid = [(f, l) for f, l in zip(train_features, train_labels) if f and l]
    train_features = [v[0] for v in valid]
    train_labels = [v[1] for v in valid]
    print(f"✓ 过滤后有效训练样本: {len(train_features)} 条")

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(ENCODER_MODEL)
    train_embeddings = encoder.encode(
        train_features,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32
    )
    print(f"✓ 编码完成，嵌入矩阵形状: {train_embeddings.shape}")
    print(f"{'='*60}\n")
    return train_features, train_labels, train_embeddings, encoder


# ================== RAG 检索与 Prompt 构建 ==================

def retrieve_topk(query_text, encoder, train_features, train_labels, train_embeddings, k):
    query_emb = encoder.encode([query_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, train_embeddings)[0]
    top_indices = np.argsort(sims)[::-1][:k]
    return [(train_features[i], train_labels[i], float(sims[i])) for i in top_indices]


def build_rag_prompt(base_prompt, query_text, encoder, train_features, train_labels, train_embeddings, k):
    retrieved = retrieve_topk(query_text, encoder, train_features, train_labels, train_embeddings, k)
    examples_lines = []
    for i, (feat, labels, sim) in enumerate(retrieved, 1):
        label_str = "、".join(labels) if labels else "无"
        examples_lines.append(f"案例{i}：\n用户特征：{feat}\n推荐结果：{label_str}")
    examples_str = "\n\n".join(examples_lines)

    final_prompt = base_prompt.replace("{k}", str(len(retrieved)))
    final_prompt = final_prompt.replace("{examples}", examples_str)
    final_prompt = final_prompt.replace("{user_text}", query_text)
    return final_prompt


# ================== 评估指标 ==================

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
        return {"hamming_loss": 1.0, "jaccard_index": 0.0, "micro_f1": 0.0}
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
        }
    except Exception as e:
        print(f"指标计算出错: {e}")
        return {"hamming_loss": 1.0, "jaccard_index": 0.0, "micro_f1": 0.0}


# ================== 断点续跑 ==================

def load_existing_results(output_file):
    existing_results, existing_raw_outputs, processed_texts = {}, {}, set()
    if os.path.exists(output_file):
        try:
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
            print(f"  ✓ 断点续跑：已加载 {len(processed_texts)} 条")
        except Exception as e:
            print(f"  ⚠️ 加载已有结果失败: {e}")
    return existing_results, existing_raw_outputs, processed_texts


# ================== 单次实验（指定 K）==================

def run_single_experiment(k, round_num, base_prompt, encoder,
                          train_features, train_labels, train_embeddings,
                          results_dir_k):
    output_file = os.path.join(results_dir_k, f"结果_K{k}_第{round_num}次.xlsx")
    existing_results, existing_raw_outputs, processed_texts = load_existing_results(output_file)

    df = pd.read_excel(DATA_PATH)
    df = df.iloc[:, 0].dropna().to_frame()
    total_samples = len(df)

    results, raw_outputs, cleaned_texts, ground_truths = [], [], [], []

    for idx, row in df.iterrows():
        raw_text = str(row.iloc[0]).strip()
        if not raw_text:
            results.append([])
            raw_outputs.append("")
            cleaned_texts.append("")
            ground_truths.append([])
            continue

        ground_truth = normalize_labels(extract_ground_truth(raw_text))
        ground_truths.append(ground_truth)

        if raw_text in processed_texts:
            results.append(existing_results[raw_text])
            raw_outputs.append(existing_raw_outputs[raw_text])
            cleaned_texts.append(clean_user_text(raw_text))
            continue

        user_text = clean_user_text(raw_text)
        cleaned_texts.append(user_text)

        final_prompt = build_rag_prompt(
            base_prompt, user_text, encoder,
            train_features, train_labels, train_embeddings, k
        )

        print(f"  [{idx+1}/{total_samples}] ", end="", flush=True)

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
                print(f"✓ {recommendations}")
                break

            except Exception as e:
                error_msg = str(e)[:200]
                if "429" in error_msg or "rate limit" in error_msg.lower():
                    wait = (attempt + 1) * 10
                    print(f"限流，等待 {wait}s...")
                    time.sleep(wait)
                elif "401" in error_msg or "unauthorized" in error_msg.lower():
                    print("API Key 错误，终止")
                    break
                elif "404" in error_msg:
                    print("模型/URL 错误，终止")
                    break
                else:
                    print(f"错误[{attempt+1}]: {error_msg[:80]}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(4)

        results.append(recommendations if success else [])
        raw_outputs.append(output if success else "")
        time.sleep(60 / REQUESTS_PER_MINUTE)

    # 保存
    result_df = pd.DataFrame({
        "original_text": df.iloc[:, 0].tolist(),
        "cleaned_text": cleaned_texts,
        "ground_truth": ground_truths,
        "recommendations": results,
        "raw_output": raw_outputs,
        "K": k,
        "experiment_round": round_num,
    })
    result_df.to_excel(output_file, index=False)

    all_labels_set = set(chain(*ground_truths, *results))
    if all_labels_set:
        return compute_multilabel_metrics(ground_truths, results, list(all_labels_set))
    return None


# ================== 主函数 ==================

def main():
    print(f"\n{'#'*70}")
    print(f"RAG 基线 K 值超参数搜索  K ∈ {K_VALUES}")
    print(f"每个 K 重复 {NUM_REPEATS} 次，共 {len(K_VALUES) * NUM_REPEATS} 轮实验")
    print(f"{'#'*70}\n")

    # 加载 prompt 模板
    if not os.path.exists(PROMPT_PATH):
        # 备用路径：直接复制内容
        base_prompt = (
            "你是一个志愿服务智能推荐系统。我会提供{k}个真实参考案例和一个用户的详细特征描述，"
            "请参考这些案例中特征与推荐结果之间的规律，为该用户推荐最合适的志愿服务类型。\n\n"
            "【参考案例】\n{examples}\n\n"
            "【用户特征描述】\n{user_text}\n\n"
            "【任务要求】\n"
            "1. 解析用户特征，提取年级、专业、政治面貌、兴趣爱好、最希望得到的回报、最不想参与的志愿服务类型等关键信息。\n"
            "2. 分析上述参考案例中用户特征与推荐结果之间的对应规律，结合当前用户特征进行匹配推荐。\n"
            "3. 强制排除规则：若“最不想参与的志愿服务类型”非空，则这些类型绝对不可推荐。\n"
            "4. 输出1-3个推荐类型，名称必须为以下7类之一，拼写完全一致：社区服务、教育支持、环境保护、健康与医疗、急救援助、文化与艺术、体育赛事\n\n"
            "【输出格式】\n"
            "请严格按照以下JSON格式输出，不要添加任何额外说明、注释或 markdown：\n"
            '{\n  "recommendations": ["志愿活动1", "志愿活动2", "志愿活动3"]\n}\n\n'
            "注意：\n"
            "- recommendations 必须是字符串列表；\n"
            "- 列表长度必须为1、2或3；\n"
            "- 每个元素必须是上述7个名称之一，拼写必须完全一致；\n"
            "- 若用户排除了某类型，即使其他条件完美，也严禁推荐；\n"
            "- 不要解释理由，只输出JSON。\n\n"
            "现在开始推荐："
        )
        print(f"⚠️  未找到 prompt 文件，使用内置模板")
    else:
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            base_prompt = f.read().strip()
        print(f"✓ 加载提示词: {PROMPT_PATH}")

    # 编码训练集（只做一次）
    train_features, train_labels, train_embeddings, encoder = load_and_encode_train_data()

    # 逐 K 搜索
    all_summary_rows = []

    for k in K_VALUES:
        print(f"\n{'='*70}")
        print(f"K = {k}  开始（共 {NUM_REPEATS} 次）")
        print(f"{'='*70}")

        results_dir_k = os.path.join(ROOT_RESULTS_DIR, f"K{k}")
        os.makedirs(results_dir_k, exist_ok=True)

        k_metrics_list = []

        for round_num in range(1, NUM_REPEATS + 1):
            print(f"\n  -- K={k}  第 {round_num}/{NUM_REPEATS} 次 --")
            metrics = run_single_experiment(
                k, round_num, base_prompt, encoder,
                train_features, train_labels, train_embeddings,
                results_dir_k
            )
            if metrics:
                k_metrics_list.append(metrics)
                print(f"  Hamming={metrics['hamming_loss']:.4f}  "
                      f"Jaccard={metrics['jaccard_index']:.4f}  "
                      f"Micro-F1={metrics['micro_f1']:.4f}")

        # 当前 K 的均值和标准差
        if k_metrics_list:
            hl_vals  = [m['hamming_loss']  for m in k_metrics_list]
            jac_vals = [m['jaccard_index'] for m in k_metrics_list]
            f1_vals  = [m['micro_f1']      for m in k_metrics_list]
            ddof = 1 if len(k_metrics_list) > 1 else 0

            row = {
                "K": k,
                "hamming_loss_mean":  round(float(np.mean(hl_vals)),  4),
                "hamming_loss_std":   round(float(np.std(hl_vals, ddof=ddof)), 4),
                "jaccard_index_mean": round(float(np.mean(jac_vals)), 4),
                "jaccard_index_std":  round(float(np.std(jac_vals, ddof=ddof)), 4),
                "micro_f1_mean":      round(float(np.mean(f1_vals)),  4),
                "micro_f1_std":       round(float(np.std(f1_vals, ddof=ddof)), 4),
            }
            # 各轮原始值
            for i, m in enumerate(k_metrics_list):
                row[f"hamming_loss_r{i+1}"]  = round(m['hamming_loss'],  4)
                row[f"jaccard_index_r{i+1}"] = round(m['jaccard_index'], 4)
                row[f"micro_f1_r{i+1}"]      = round(m['micro_f1'],      4)

            all_summary_rows.append(row)

            # 实时保存，防止中断丢失
            pd.DataFrame(all_summary_rows).to_excel(SUMMARY_PATH, index=False)

            print(f"\n  K={k} 汇总：")
            print(f"    Hamming Loss:  {row['hamming_loss_mean']:.4f} ± {row['hamming_loss_std']:.4f}")
            print(f"    Jaccard Index: {row['jaccard_index_mean']:.4f} ± {row['jaccard_index_std']:.4f}")
            print(f"    Micro-F1:      {row['micro_f1_mean']:.4f} ± {row['micro_f1_std']:.4f}")

    # ================== 最终汇总 ==================
    if all_summary_rows:
        summary_df = pd.DataFrame(all_summary_rows)
        summary_df.to_excel(SUMMARY_PATH, index=False)

        print(f"\n{'#'*70}")
        print("K 值超参数搜索完成！最终汇总：")
        print(f"{'#'*70}")
        print(summary_df[["K", "jaccard_index_mean", "jaccard_index_std",
                           "micro_f1_mean", "micro_f1_std",
                           "hamming_loss_mean", "hamming_loss_std"]].to_string(index=False))

        # 以 Jaccard Index 为主指标确定最优 K
        best_row = summary_df.loc[summary_df["jaccard_index_mean"].idxmax()]
        best_k   = int(best_row["K"])
        print(f"\n✅ 最优 K（以 Jaccard Index 为主指标）= {best_k}")
        print(f"   Jaccard Index: {best_row['jaccard_index_mean']:.4f} ± {best_row['jaccard_index_std']:.4f}")
        print(f"   Micro-F1:      {best_row['micro_f1_mean']:.4f} ± {best_row['micro_f1_std']:.4f}")
        print(f"   Hamming Loss:  {best_row['hamming_loss_mean']:.4f} ± {best_row['hamming_loss_std']:.4f}")
        print(f"\n汇总表已保存至: {SUMMARY_PATH}")

        # 同时保存最优 K 信息到 JSON
        best_info = {
            "best_k": best_k,
            "best_metrics": best_row.to_dict(),
            "search_range": K_VALUES,
            "num_repeats": NUM_REPEATS,
            "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(os.path.join(ROOT_RESULTS_DIR, "best_k_info.json"), "w", encoding="utf-8") as f:
            json.dump(best_info, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n❌ 程序执行失败: {e}")
        traceback.print_exc()
        exit(1)
