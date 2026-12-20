import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_SCRIPT_PATH = SCRIPT_DIR / "kimi_field_occlusion_explainer.py"


def load_base_module():
    spec = importlib.util.spec_from_file_location("kfoe", BASE_SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_cache_key(base, user_text):
    payload = {
        "prompt_version": base.PROMPT_VERSION,
        "model": base.MODEL,
        "user_text": user_text,
    }
    return hashlib.md5(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def main():
    base = load_base_module()
    cache = base.load_cache()

    output_xlsx = base.RESULTS_DIR / "kimi_field_occlusion_results_from_cache.xlsx"
    bar_plot_path = base.RESULTS_DIR / "global_field_importance_bar_from_cache.png"
    heatmap_path = base.RESULTS_DIR / "field_category_importance_heatmap_from_cache.png"
    coverage_json_path = base.RESULTS_DIR / "cache_coverage_summary.json"

    df = pd.read_excel(base.DATA_PATH, header=None)
    raw_texts = df.iloc[:, 0].dropna().astype(str).tolist()
    if base.MAX_SAMPLES is not None:
        raw_texts = raw_texts[: base.MAX_SAMPLES]

    sample_rows = []
    local_rows = []
    local_wide_rows = []
    missing_rows = []

    total_required_requests = len(raw_texts) * (1 + len(base.INPUT_FIELDS))
    baseline_hit_count = 0
    complete_sample_count = 0

    for sample_id, raw_text in enumerate(raw_texts, start=1):
        fields = base.parse_structured_fields(raw_text)
        ground_truth = base.split_labels(fields.get(base.TARGET_FIELD, ""))
        model_input = base.build_model_input(fields)

        baseline_key = make_cache_key(base, model_input)
        baseline_result = cache.get(baseline_key)

        if baseline_result is None:
            missing_rows.append(
                {
                    "sample_id": sample_id,
                    "entry_type": "baseline",
                    "field_cn": "",
                    "field_en": "",
                }
            )
            for field_cn, field_en in base.INPUT_FIELDS.items():
                missing_rows.append(
                    {
                        "sample_id": sample_id,
                        "entry_type": "masked",
                        "field_cn": field_cn,
                        "field_en": field_en,
                    }
                )
            sample_rows.append(
                {
                    "sample_id": sample_id,
                    "ground_truth": " | ".join(ground_truth),
                    "baseline_cached": False,
                    "masked_cached_count": 0,
                    "masked_missing_count": len(base.INPUT_FIELDS),
                    "complete_cached": False,
                    "missing_fields_en": "ALL",
                    "original_text": raw_text,
                }
            )
            continue

        baseline_hit_count += 1
        baseline_scores = baseline_result["scores"]
        baseline_recommendations = baseline_result["recommendations"]
        masked_hit_count = 0
        missing_fields_en = []

        wide_row = {
            "sample_id": sample_id,
            "ground_truth": " | ".join(ground_truth),
            "baseline_recommendations": " | ".join(baseline_recommendations),
        }

        for field_cn, field_en in base.INPUT_FIELDS.items():
            masked_input = base.build_model_input(fields, masked_field=field_cn)
            masked_key = make_cache_key(base, masked_input)
            masked_result = cache.get(masked_key)

            if masked_result is None:
                missing_rows.append(
                    {
                        "sample_id": sample_id,
                        "entry_type": "masked",
                        "field_cn": field_cn,
                        "field_en": field_en,
                    }
                )
                missing_fields_en.append(field_en)
                wide_row[field_en] = None
                continue

            masked_hit_count += 1
            masked_scores = masked_result["scores"]
            masked_recommendations = masked_result["recommendations"]

            metrics = base.compute_local_metrics(
                baseline_scores=baseline_scores,
                masked_scores=masked_scores,
                baseline_recommendations=baseline_recommendations,
                masked_recommendations=masked_recommendations,
            )

            row = {
                "sample_id": sample_id,
                "field_cn": field_cn,
                "field_en": field_en,
                "ground_truth": " | ".join(ground_truth),
                "baseline_recommendations": " | ".join(baseline_recommendations),
                "masked_recommendations": " | ".join(masked_recommendations),
                "importance_score": metrics["importance_score"],
                "total_variation": metrics["total_variation"],
                "js_divergence": metrics["js_divergence"],
                "topk_jaccard": metrics["topk_jaccard"],
                "baseline_scores_json": base.serialize_score_map(baseline_scores),
                "masked_scores_json": base.serialize_score_map(masked_scores),
                "masked_input_text": masked_input,
            }

            for category in base.CATEGORIES_CN:
                row[f"drop_{category}"] = metrics["positive_drop"][category]
                row[f"delta_{category}"] = metrics["signed_delta"][category]

            local_rows.append(row)
            wide_row[field_en] = metrics["importance_score"]

        local_wide_rows.append(wide_row)

        is_complete = masked_hit_count == len(base.INPUT_FIELDS)
        if is_complete:
            complete_sample_count += 1

        sample_rows.append(
            {
                "sample_id": sample_id,
                "ground_truth": " | ".join(ground_truth),
                "baseline_cached": True,
                "masked_cached_count": masked_hit_count,
                "masked_missing_count": len(base.INPUT_FIELDS) - masked_hit_count,
                "complete_cached": is_complete,
                "missing_fields_en": " | ".join(missing_fields_en),
                "baseline_recommendations": " | ".join(baseline_recommendations),
                "baseline_scores_json": base.serialize_score_map(baseline_scores),
                "clean_model_input": model_input,
                "original_text": raw_text,
            }
        )

    if not local_rows:
        raise RuntimeError("No cached baseline/masked pairs were found. Cannot build plots.")

    sample_df = pd.DataFrame(sample_rows)
    local_df = pd.DataFrame(local_rows)
    local_wide_df = pd.DataFrame(local_wide_rows)
    missing_df = pd.DataFrame(missing_rows)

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

    drop_columns = [f"drop_{category}" for category in base.CATEGORIES_CN]
    category_drop_df = (
        local_df.groupby(["field_cn", "field_en"], as_index=False)[drop_columns]
        .mean()
        .sort_values("field_en")
        .reset_index(drop=True)
    )

    heatmap_df = category_drop_df.set_index("field_en")[drop_columns]
    heatmap_df = heatmap_df.reindex(list(base.INPUT_FIELDS.values()))
    heatmap_df.columns = [
        base.CATEGORY_EN[column.replace("drop_", "")] for column in heatmap_df.columns
    ]
    heatmap_df = heatmap_df.fillna(0.0)

    base.BAR_PLOT_PATH = bar_plot_path
    base.HEATMAP_PATH = heatmap_path
    base.plot_global_importance(global_df)
    base.plot_category_heatmap(heatmap_df)

    coverage_summary = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": str(base.DATA_PATH),
        "cache_path": str(base.CACHE_PATH),
        "results_workbook": str(output_xlsx),
        "bar_plot": str(bar_plot_path),
        "heatmap_plot": str(heatmap_path),
        "total_samples": len(raw_texts),
        "input_fields_per_sample": len(base.INPUT_FIELDS),
        "total_required_requests": total_required_requests,
        "cache_entries_found": len(cache),
        "baseline_hit_count": baseline_hit_count,
        "complete_sample_count": complete_sample_count,
        "partial_sample_count": int(sample_df["baseline_cached"].sum() - complete_sample_count),
        "missing_entry_count": len(missing_rows),
        "available_request_pairs_for_metrics": len(local_rows),
        "request_coverage_ratio": round((baseline_hit_count + len(local_rows)) / total_required_requests, 6),
    }

    meta_df = pd.DataFrame(
        [
            ("model", base.MODEL),
            ("prompt_version", base.PROMPT_VERSION),
            ("total_samples", len(raw_texts)),
            ("input_fields_per_sample", len(base.INPUT_FIELDS)),
            ("total_required_requests", total_required_requests),
            ("cache_entries_found", len(cache)),
            ("baseline_hit_count", baseline_hit_count),
            ("complete_sample_count", complete_sample_count),
            ("partial_sample_count", int(sample_df["baseline_cached"].sum() - complete_sample_count)),
            ("missing_entry_count", len(missing_rows)),
            ("available_request_pairs_for_metrics", len(local_rows)),
            (
                "request_coverage_ratio",
                round((baseline_hit_count + len(local_rows)) / total_required_requests, 6),
            ),
            (
                "notes",
                "Workbook and plots are reconstructed only from cached API responses. Missing cached entries are excluded.",
            ),
        ],
        columns=["item", "value"],
    )

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        sample_df.to_excel(writer, sheet_name="sample_summary", index=False)
        local_df.to_excel(writer, sheet_name="local_explanations", index=False)
        local_wide_df.to_excel(writer, sheet_name="local_importance_wide", index=False)
        global_df.to_excel(writer, sheet_name="global_importance", index=False)
        category_drop_df.to_excel(writer, sheet_name="field_category_drop", index=False)
        missing_df.to_excel(writer, sheet_name="missing_cache_entries", index=False)
        meta_df.to_excel(writer, sheet_name="run_meta", index=False)

    coverage_json_path.write_text(
        json.dumps(coverage_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Rebuilt workbook: {output_xlsx}")
    print(f"Bar plot: {bar_plot_path}")
    print(f"Heatmap: {heatmap_path}")
    print(f"Coverage summary: {coverage_json_path}")
    print(json.dumps(coverage_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
