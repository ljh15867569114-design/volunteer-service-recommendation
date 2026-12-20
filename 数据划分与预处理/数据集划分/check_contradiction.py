import pandas as pd
import os

# 配置参数（根据你的需求）
SEP = '┋'
WANT_COL = '想参与的志愿服务类型'
NOT_WANT_COL = '最不想参与的志愿服务类型'

# 主数据文件（你现在要检查的）
raw_path = "original_data.xlsx"
# 对应的独热编码扩展文件（如果存在）
enc_path = "original_data_扩展版_独热编码.xlsx"


def find_overlap_indices(path):
    """
    检查指定 Excel 文件中是否存在 WANT_COL 和 NOT_WANT_COL 的交集。
    返回 (df, bad_indices)。
    若缺少任一列，返回 (None, None)。
    """
    df = pd.read_excel(path)
    if WANT_COL not in df.columns or NOT_WANT_COL not in df.columns:
        return None, None

    bad = []
    for i, r in df.iterrows():
        w = r[WANT_COL]
        nw = r[NOT_WANT_COL]

        # 跳过缺失值或非字符串类型
        if pd.isna(w) or pd.isna(nw) or not isinstance(w, str) or not isinstance(nw, str):
            continue

        # 分割并清理空格
        want_set = set(s.strip() for s in w.split(SEP) if s.strip())
        not_want_set = set(s.strip() for s in nw.split(SEP) if s.strip())

        # 检查交集
        if want_set & not_want_set:
            bad.append(i)

    return df, bad


def main():
    # 切换到脚本所在目录
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)

    # 检查主文件是否存在
    if not os.path.isfile(raw_path):
        print(f"❌ 错误：{raw_path} 不存在！请确认文件名和路径。")
        return

    # 执行检查
    df, bad = find_overlap_indices(raw_path)
    if df is None:
        print(f"⚠️ 跳过（缺少 '{WANT_COL}' 或 '{NOT_WANT_COL}' 列）: {raw_path}")
        return

    n_bad = len(bad)
    if n_bad == 0:
        print(f"✅ [{raw_path}] 未发现矛盾样本，无需修改。")
        return

    # 删除矛盾行
    df_clean = df.drop(index=bad)
    df_clean.to_excel(raw_path, index=False)
    print(f"🧹 [{raw_path}] 已删除 {n_bad} 行矛盾样本，并覆盖保存（剩余 {len(df_clean)} 行）")

    # 同步处理独热编码文件（如果存在）
    if os.path.isfile(enc_path):
        enc = pd.read_excel(enc_path)
        if len(enc) != len(df):
            print(f"  ⚠️ 警告: {enc_path} 行数 ({len(enc)}) 与原始数据 ({len(df)}) 不一致，跳过同步清理。")
        else:
            enc_clean = enc.drop(index=bad)
            enc_clean.to_excel(enc_path, index=False)
            print(f"🧹 [{enc_path}] 已同步删除 {n_bad} 行并覆盖保存（剩余 {len(enc_clean)} 行）")
    else:
        print(f"  ℹ️ （未找到独热编码文件: {enc_path}，仅清理了主数据）")

    print("✅ 数据清洗完成！")


if __name__ == "__main__":
    main()