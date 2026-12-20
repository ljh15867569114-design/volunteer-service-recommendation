import ast
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================
# Core configuration
# =========================
BASE_URL = "https://api.moonshot.cn/v1"
MODEL = "kimi-k2-turbo-preview"
REQUESTS_PER_MINUTE = 20
MAX_RETRIES = 3
TIMEOUT = 120
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 1200
RANDOM_SEED = 42
TOP_K_RECOMMENDATIONS = 3
MAX_SAMPLES = None  # Set an integer for a quick pilot run.
PROMPT_VERSION = "kimi_occlusion_v1"

np.random.seed(RANDOM_SEED)


# =========================
# Taxonomy and field schema
# =========================
CATEGORIES_CN = [
    "社区服务",
    "教育支持",
    "环境保护",
    "健康与医疗",
    "应急救助",
    "文化与艺术",
    "体育赛事",
]

CATEGORY_EN = OrderedDict(
    [
        ("社区服务", "Community"),
        ("教育支持", "Education"),
        ("环境保护", "Environment"),
        ("健康与医疗", "Health"),
        ("应急救助", "Emergency"),
        ("文化与艺术", "Culture"),
        ("体育赛事", "Sports"),
    ]
)

INPUT_FIELDS = OrderedDict(
    [
        ("年级", "Grade"),
        ("专业", "Major"),
        ("政治面貌", "Politics"),
        ("兴趣爱好", "Interests"),
        ("空余时间", "Free Time"),
        ("近两年参与志愿服务次数", "Service Count"),
        ("过往参与志愿服务感受", "Past Feeling"),
        ("最希望得到的回报是", "Expected Return"),
        ("未来参与志愿服务的意愿", "Future Intention"),
        ("对志愿服务的了解程度", "Service Knowledge"),
        ("受到外界的影响为", "External Influence"),
        ("最不想参与的志愿服务有", "Least Wanted"),
    ]
)

TARGET_FIELD = "想参与志愿服务类型为"

RAW_FIELDS = [
    "年级",
    "专业",
    "政治面貌",
    "兴趣爱好",
    "空余时间",
    "近两年参与志愿服务次数",
    "过往参与志愿服务感受",
    "最希望得到的回报是",
    TARGET_FIELD,
    "未来参与志愿服务的意愿",
    "对志愿服务的了解程度",
    "受到外界的影响为",
    "最不想参与的志愿服务有",
]

LABEL_ALIASES = {
    "急救救助": "应急救助",
    "急救援助": "应急救助",
    "应急援助": "应急救助",
    "文化与艺术": "文化与艺术",
    "文化艺术": "文化与艺术",
}


# =========================
# Paths
# =========================
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "test_set_无缺失_描述性语句.xlsx"
RESULTS_DIR = SCRIPT_DIR / "field_occlusion_explanations"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = RESULTS_DIR / "api_cache.json"
DETAILS_XLSX_PATH = RESULTS_DIR / "kimi_field_occlusion_results.xlsx"
META_JSON_PATH = RESULTS_DIR / "run_metadata.json"
BAR_PLOT_PATH = RESULTS_DIR / "global_field_importance_bar.png"
HEATMAP_PATH = RESULTS_DIR / "field_category_importance_heatmap.png"


# =========================
# Plot style (SCI-oriented)
# =========================
plt.rcParams["font.family"] = "Arial"
plt.rcParams["font.size"] = 16
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.unicode_minus"] = False


PROMPT_TEMPLATE = """
你是一个严格的志愿服务推荐评分器。请根据输入的用户特征，对 7 类志愿服务分别给出相对适配分数。

评分要求：
1. 必须对下面 7 个类别全部给分，键名必须与类别名称完全一致：
   社区服务、教育支持、环境保护、健康与医疗、应急救助、文化与艺术、体育赛事
2. 分数范围为 0 到 100，数值越大表示越适合。
3. 如果用户在“最不想参与的志愿服务有”中明确排除了某个类别，则该类别分数必须为 0。
4. recommendations 字段必须按分数从高到低给出 1-3 个最适合的类别。
5. 不要输出解释，不要输出 markdown，不要输出任何额外文字，只能输出 JSON。

用户特征：
{user_text}

输出 JSON 格式如下：
{{
  "scores": {{
    "社区服务": 0,
    "教育支持": 0,
    "环境保护": 0,
    "健康与医疗": 0,
    "应急救助": 0,
    "文化与艺术": 0,
    "体育赛事": 0
  }},
  "recommendations": ["类别1", "类别2", "类别3"]
}}
""".strip()


LAST_REQUEST_TS = None


def discover_api_key():
    env_key = os.getenv("MOONSHOT_API_KEY", "").strip()
    if env_key:
        return env_key

    raise RuntimeError("请设置 MOONSHOT_API_KEY")


def load_cache():
    if CACHE_PATH.exists():
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def enforce_rate_limit():
    global LAST_REQUEST_TS

    interval = 60.0 / REQUESTS_PER_MINUTE
    now = time.time()
    if LAST_REQUEST_TS is not None:
        elapsed = now - LAST_REQUEST_TS
        if elapsed < interval:
            time.sleep(interval - elapsed)
    LAST_REQUEST_TS = time.time()


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_label(label):
    cleaned = str(label).strip()
    return LABEL_ALIASES.get(cleaned, cleaned)


def split_labels(text):
    text = normalize_text(text)
    if not text or text in {"无", "未提供", "无。"}:
        return []

    labels = []
    for item in re.split(r"[、,，/；;]\s*", text):
        item = normalize_label(item.strip(" 。"))
        if item and item in CATEGORIES_CN and item not in labels:
            labels.append(item)
    return labels


def parse_structured_fields(raw_text):
    text = normalize_text(raw_text).rstrip("。")
    fields = {}

    for idx, field_name in enumerate(RAW_FIELDS):
        following = RAW_FIELDS[idx + 1 :]
        if following:
            next_union = "|".join(re.escape(item) for item in following)
            pattern = (
                rf"{re.escape(field_name)}[：:](.*?)(?=，(?:{next_union})[：:]|$)"
            )
        else:
            pattern = rf"{re.escape(field_name)}[：:](.*)$"

        match = re.search(pattern, text)
        value = match.group(1).strip(" ，。;；") if match else "未提供"
        fields[field_name] = value if value else "未提供"

    return fields


def build_model_input(fields, masked_field=None):
    segments = []
    for field_name in INPUT_FIELDS.keys():
        value = fields.get(field_name, "未提供")
        if masked_field == field_name:
            value = "未提供"
        if not value:
            value = "未提供"
        segments.append(f"{field_name}：{value}")
    return "，".join(segments) + "。"


def score_vector_from_map(score_map):
    return np.array([float(score_map.get(category, 0.0)) for category in CATEGORIES_CN], dtype=float)


def normalize_score_map(raw_scores):
    parsed_scores = {}
    for category in CATEGORIES_CN:
        raw_value = 0.0
        if isinstance(raw_scores, dict):
            raw_value = raw_scores.get(category, 0.0)

        if isinstance(raw_value, str):
            raw_value = raw_value.strip().replace("%", "")

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            value = 0.0

        if math.isnan(value) or math.isinf(value):
            value = 0.0

        parsed_scores[category] = max(0.0, value)

    total = sum(parsed_scores.values())
    if total <= 0:
        return {category: 0.0 for category in CATEGORIES_CN}

    return {category: value / total for category, value in parsed_scores.items()}


def derive_recommendations(score_map):
    ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
    positive = [name for name, score in ranked if score > 0]
    if not positive:
        return [name for name, _ in ranked[:TOP_K_RECOMMENDATIONS]]
    return positive[:TOP_K_RECOMMENDATIONS]


def parse_response_content(content):
    cleaned = normalize_text(content)
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    left = cleaned.find("{")
    right = cleaned.rfind("}")
    if left == -1 or right == -1 or right <= left:
        raise ValueError(f"无法从模型输出中提取 JSON：{content[:200]}")

    json_text = cleaned[left : right + 1]

    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError:
        payload = ast.literal_eval(json_text)

    score_map = normalize_score_map(payload.get("scores", {}))

    raw_recommendations = payload.get("recommendations", [])
    recommendations = []
    if isinstance(raw_recommendations, list):
        for item in raw_recommendations:
            normalized = normalize_label(str(item).strip())
            if normalized in CATEGORIES_CN and normalized not in recommendations:
                recommendations.append(normalized)

    if not recommendations:
        recommendations = derive_recommendations(score_map)

    recommendations = recommendations[:TOP_K_RECOMMENDATIONS]
    return score_map, recommendations


def build_messages(user_text):
    return [
        {
            "role": "system",
            "content": "你是一个稳定、可重复的志愿服务推荐评分器，只允许输出 JSON。",
        },
        {"role": "user", "content": PROMPT_TEMPLATE.format(user_text=user_text)},
    ]


def request_scores(api_key, cache, user_text):
    cache_key = hashlib.md5(
        json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "model": MODEL,
                "user_text": user_text,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    if cache_key in cache:
        return cache[cache_key]

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            enforce_rate_limit()
            request_payload = json.dumps(
                {
                    "model": MODEL,
                    "messages": build_messages(user_text),
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "max_tokens": MAX_TOKENS,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            request = urllib.request.Request(
                url=f"{BASE_URL.rstrip('/')}/chat/completions",
                data=request_payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                payload = json.loads(response.read().decode("utf-8"))
            raw_output = payload["choices"][0]["message"]["content"].strip()
            score_map, recommendations = parse_response_content(raw_output)

            result = {
                "scores": score_map,
                "recommendations": recommendations,
                "raw_output": raw_output,
            }
            cache[cache_key] = result
            save_cache(cache)
            return result

        except Exception as exc:
            last_error = exc
            wait_seconds = min(12, 2 * attempt)
            print(f"请求失败，第 {attempt}/{MAX_RETRIES} 次重试：{exc}")
            time.sleep(wait_seconds)

    raise RuntimeError(f"多次请求 Kimi 失败：{last_error}")


def jaccard_similarity(items_a, items_b):
    set_a = set(items_a)
    set_b = set(items_b)
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def kl_divergence(p, q):
    eps = 1e-12
    return float(np.sum(p * np.log((p + eps) / (q + eps))))


def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def compute_local_metrics(baseline_scores, masked_scores, baseline_recommendations, masked_recommendations):
    baseline_vec = score_vector_from_map(baseline_scores)
    masked_vec = score_vector_from_map(masked_scores)

    positive_drops = np.maximum(baseline_vec - masked_vec, 0.0)
    signed_deltas = baseline_vec - masked_vec
    top_categories = baseline_recommendations[:TOP_K_RECOMMENDATIONS]

    if top_categories:
        top_indices = [CATEGORIES_CN.index(category) for category in top_categories]
        importance_score = float(np.mean(positive_drops[top_indices]))
    else:
        importance_score = float(np.mean(positive_drops))

    total_variation = float(0.5 * np.sum(np.abs(baseline_vec - masked_vec)))
    js_value = float(js_divergence(baseline_vec, masked_vec))
    topk_jaccard = float(jaccard_similarity(baseline_recommendations, masked_recommendations))

    per_category_positive_drop = {
        category: float(positive_drops[idx]) for idx, category in enumerate(CATEGORIES_CN)
    }
    per_category_signed_delta = {
        category: float(signed_deltas[idx]) for idx, category in enumerate(CATEGORIES_CN)
    }

    return {
        "importance_score": importance_score,
        "total_variation": total_variation,
        "js_divergence": js_value,
        "topk_jaccard": topk_jaccard,
        "positive_drop": per_category_positive_drop,
        "signed_delta": per_category_signed_delta,
    }


def apply_axis_font(ax):
    for label in ax.get_xticklabels():
        label.set_fontsize(16)
        label.set_fontweight("bold")
        label.set_fontname("Arial")
    for label in ax.get_yticklabels():
        label.set_fontsize(16)
        label.set_fontweight("bold")
        label.set_fontname("Arial")
    ax.title.set_fontsize(16)
    ax.title.set_fontweight("bold")
    ax.title.set_fontname("Arial")
    ax.xaxis.label.set_fontsize(16)
    ax.xaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontname("Arial")
    ax.yaxis.label.set_fontsize(16)
    ax.yaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontname("Arial")


def plot_global_importance(global_df):
    plot_df = global_df.sort_values("mean_importance", ascending=True)

    fig_height = max(8, 0.75 * len(plot_df))
    fig, ax = plt.subplots(figsize=(14, fig_height))
    bars = ax.barh(plot_df["field_en"], plot_df["mean_importance"], color="#2B6CB0", alpha=0.9)

    ax.set_xlabel("Mean Occlusion Importance")
    ax.set_ylabel("Field")
    ax.set_title("Global Field Importance via Kimi Occlusion")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    for bar, value in zip(bars, plot_df["mean_importance"]):
        ax.text(
            value + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=16,
            fontweight="bold",
            fontname="Arial",
        )

    apply_axis_font(ax)
    plt.tight_layout()
    plt.savefig(BAR_PLOT_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_category_heatmap(matrix_df):
    heatmap_data = matrix_df.copy()
    heatmap_data.index.name = "Field"

    fig, ax = plt.subplots(figsize=(18, 12))
    image = ax.imshow(heatmap_data.values, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(np.arange(len(heatmap_data.columns)))
    ax.set_yticks(np.arange(len(heatmap_data.index)))
    ax.set_xticklabels(list(heatmap_data.columns), rotation=30, ha="right")
    ax.set_yticklabels(list(heatmap_data.index))
    ax.set_title("Field-Category Importance Matrix")
    ax.set_xlabel("Volunteer Category")
    ax.set_ylabel("Field")

    for i in range(heatmap_data.shape[0]):
        for j in range(heatmap_data.shape[1]):
            ax.text(
                j,
                i,
                f"{heatmap_data.iloc[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                fontname="Arial",
                color="black",
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Mean Positive Score Drop", fontsize=16, fontweight="bold", fontname="Arial")
    for label in colorbar.ax.get_yticklabels():
        label.set_fontsize(16)
        label.set_fontweight("bold")
        label.set_fontname("Arial")

    apply_axis_font(ax)
    plt.tight_layout()
    plt.savefig(HEATMAP_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)


def serialize_score_map(score_map):
    rounded = {key: round(value, 6) for key, value in score_map.items()}
    return json.dumps(rounded, ensure_ascii=False)


def main():
    api_key = discover_api_key()
    cache = load_cache()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"未找到数据文件：{DATA_PATH}")

    df = pd.read_excel(DATA_PATH, header=None)
    raw_texts = df.iloc[:, 0].dropna().astype(str).tolist()
    if MAX_SAMPLES is not None:
        raw_texts = raw_texts[:MAX_SAMPLES]

    sample_rows = []
    local_rows = []
    local_wide_rows = []

    total_samples = len(raw_texts)
    print(f"开始进行字段遮挡解释，总样本数：{total_samples}")

    for sample_id, raw_text in enumerate(raw_texts, start=1):
        fields = parse_structured_fields(raw_text)
        ground_truth = split_labels(fields.get(TARGET_FIELD, ""))
        model_input = build_model_input(fields)

        print(f"[{sample_id}/{total_samples}] 处理基线推荐...")
        baseline_result = request_scores(api_key, cache, model_input)
        baseline_scores = baseline_result["scores"]
        baseline_recommendations = baseline_result["recommendations"]

        sample_rows.append(
            {
                "sample_id": sample_id,
                "ground_truth": "、".join(ground_truth),
                "baseline_recommendations": "、".join(baseline_recommendations),
                "baseline_scores_json": serialize_score_map(baseline_scores),
                "clean_model_input": model_input,
                "original_text": raw_text,
            }
        )

        wide_row = {
            "sample_id": sample_id,
            "ground_truth": "、".join(ground_truth),
            "baseline_recommendations": "、".join(baseline_recommendations),
        }

        for field_cn, field_en in INPUT_FIELDS.items():
            masked_input = build_model_input(fields, masked_field=field_cn)
            print(f"[{sample_id}/{total_samples}] 遮挡字段：{field_cn}")
            masked_result = request_scores(api_key, cache, masked_input)
            masked_scores = masked_result["scores"]
            masked_recommendations = masked_result["recommendations"]

            metrics = compute_local_metrics(
                baseline_scores=baseline_scores,
                masked_scores=masked_scores,
                baseline_recommendations=baseline_recommendations,
                masked_recommendations=masked_recommendations,
            )

            row = {
                "sample_id": sample_id,
                "field_cn": field_cn,
                "field_en": field_en,
                "ground_truth": "、".join(ground_truth),
                "baseline_recommendations": "、".join(baseline_recommendations),
                "masked_recommendations": "、".join(masked_recommendations),
                "importance_score": metrics["importance_score"],
                "total_variation": metrics["total_variation"],
                "js_divergence": metrics["js_divergence"],
                "topk_jaccard": metrics["topk_jaccard"],
                "baseline_scores_json": serialize_score_map(baseline_scores),
                "masked_scores_json": serialize_score_map(masked_scores),
                "masked_input_text": masked_input,
            }

            for category in CATEGORIES_CN:
                row[f"drop_{category}"] = metrics["positive_drop"][category]
                row[f"delta_{category}"] = metrics["signed_delta"][category]

            local_rows.append(row)
            wide_row[field_en] = metrics["importance_score"]

        local_wide_rows.append(wide_row)

    sample_df = pd.DataFrame(sample_rows)
    local_df = pd.DataFrame(local_rows)
    local_wide_df = pd.DataFrame(local_wide_rows)

    global_df = (
        local_df.groupby(["field_cn", "field_en"], as_index=False)
        .agg(
            mean_importance=("importance_score", "mean"),
            std_importance=("importance_score", "std"),
            mean_total_variation=("total_variation", "mean"),
            mean_js_divergence=("js_divergence", "mean"),
            mean_topk_jaccard=("topk_jaccard", "mean"),
            sample_count=("sample_id", "count"),
        )
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )
    global_df["std_importance"] = global_df["std_importance"].fillna(0.0)

    drop_columns = [f"drop_{category}" for category in CATEGORIES_CN]
    category_drop_df = (
        local_df.groupby(["field_cn", "field_en"], as_index=False)[drop_columns]
        .mean()
        .sort_values("field_en")
        .reset_index(drop=True)
    )

    heatmap_df = category_drop_df.set_index("field_en")[drop_columns]
    heatmap_df.columns = [CATEGORY_EN[column.replace("drop_", "")] for column in heatmap_df.columns]
    heatmap_df = heatmap_df.loc[[field_en for field_en in INPUT_FIELDS.values()]]

    with pd.ExcelWriter(DETAILS_XLSX_PATH, engine="openpyxl") as writer:
        sample_df.to_excel(writer, sheet_name="sample_summary", index=False)
        local_df.to_excel(writer, sheet_name="local_explanations", index=False)
        local_wide_df.to_excel(writer, sheet_name="local_importance_wide", index=False)
        global_df.to_excel(writer, sheet_name="global_importance", index=False)
        category_drop_df.to_excel(writer, sheet_name="field_category_drop", index=False)

        meta_df = pd.DataFrame(
            [
                ("model", MODEL),
                ("base_url", BASE_URL),
                ("request_per_minute", REQUESTS_PER_MINUTE),
                ("temperature", TEMPERATURE),
                ("top_p", TOP_P),
                ("max_tokens", MAX_TOKENS),
                ("top_k_recommendations", TOP_K_RECOMMENDATIONS),
                ("max_samples", MAX_SAMPLES if MAX_SAMPLES is not None else "all"),
                ("prompt_version", PROMPT_VERSION),
                ("run_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                (
                    "importance_definition",
                    "Mean positive score drop on baseline top-k recommendation categories after masking one field.",
                ),
                (
                    "notes",
                    "Plots use Arial, size 16, bold. Plot labels are in English to guarantee Arial rendering.",
                ),
            ],
            columns=["item", "value"],
        )
        meta_df.to_excel(writer, sheet_name="run_meta", index=False)

    plot_global_importance(global_df)
    plot_category_heatmap(heatmap_df)

    metadata = {
        "model": MODEL,
        "base_url": BASE_URL,
        "request_per_minute": REQUESTS_PER_MINUTE,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "top_k_recommendations": TOP_K_RECOMMENDATIONS,
        "max_samples": MAX_SAMPLES if MAX_SAMPLES is not None else "all",
        "prompt_version": PROMPT_VERSION,
        "data_path": str(DATA_PATH),
        "results_workbook": str(DETAILS_XLSX_PATH),
        "bar_plot": str(BAR_PLOT_PATH),
        "heatmap_plot": str(HEATMAP_PATH),
        "cache_path": str(CACHE_PATH),
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "importance_definition": (
            "For each masked field, importance = mean positive drop of baseline top-k "
            "recommendation scores after field occlusion."
        ),
    }

    with META_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("字段遮挡解释完成。")
    print(f"结果工作簿：{DETAILS_XLSX_PATH}")
    print(f"全局字段重要性图：{BAR_PLOT_PATH}")
    print(f"字段-类别热力图：{HEATMAP_PATH}")


if __name__ == "__main__":
    main()
