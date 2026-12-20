import pandas as pd
import numpy as np
import os

# ==============================
# 1. 根据问卷定义所有固定选项（完全匹配问卷）
# ==============================

# 单选分类变量（必须从这些选项中取值）
CATEGORICAL_COLUMNS = {
    '年级': ['大一', '大二', '大三', '大四', '研究生'],
    '专业': ['医学类', '理工科类', '文科类'],
    '政治面貌': ['中共党员', '共青团员', '群众'],
    '空余时间': ['充足', '一般', '较少'],  # ✅ 修正：原为“空闲时间”
    '近两年参与志愿服务次数': ['5次以上', '3-5次', '1-2次'],
    '过往参与志愿服务感受': ['较好', '一般', '较差'],
    '未来参与志愿服务意愿': ['非常愿意', '愿意', '不愿意'],
    '你认为你对志愿服务了解吗': ['了解', '一般', '不太了解'],
    '外界(比如家人、学校、同学、组织)对你参与志愿服务产生了什么影响': ['正面影响', '负面影响']
}

# 多选题选项（用于拆分）
INTEREST_OPTIONS = ['社区服务', '学习与教育', '医疗服务', '户外活动', '文化艺术', '体育运动', '编程实践']
REWARD_OPTIONS = ['加学分', '纪念品', '荣誉证书', '奖金', '技能提升', '社会认可', '获得快乐', '交新朋友']

# ✅ 志愿服务类型（完全匹配问卷：注意是“急救援助”）
SERVICE_TYPES = [
    '社区服务',
    '教育支持',
    '环境保护',
    '健康与医疗',
    '急救援助',        # ✅ 关键修正！
    '文化与艺术',
    '体育赛事'
]

# 列名常量
WANT_COL = '想参与的志愿服务类型'
NOT_WANT_COL = '最不想参与的志愿服务类型'

def load_data(file_path):
    """加载单个数据文件"""
    print(f"正在加载: {file_path}")
    df = pd.read_excel(file_path)
    print(f"  数据形状: {df.shape}")
    return df

def split_multi_value_feature(df, column_name, valid_options, prefix, separator='┋'):
    """将多值特征拆分为多个二值特征（基于问卷选项），空值编码为0"""
    if column_name not in df.columns:
        return df, []
    
    new_columns_dict = {}
    for option in valid_options:
        col_name = f"{prefix}_{option}"
        new_columns_dict[col_name] = df[column_name].apply(
            lambda x, opt=option: 1 if (pd.notna(x) and isinstance(x, str) and str(x).strip() != '' and opt in str(x).split(separator)) else 0
        )
    
    new_df = pd.DataFrame(new_columns_dict, index=df.index)
    df = pd.concat([df, new_df], axis=1)
    df = df.drop(columns=[column_name])
    return df, list(new_columns_dict.keys())

def encode_categorical_features(df, categorical_map):
    """对分类特征进行独热编码，使用预定义类别，空值编码为0"""
    encoded_df = df.copy()
    
    for col, categories in categorical_map.items():
        if col not in encoded_df.columns:
            continue
        
        current_series = encoded_df[col].astype(str).replace('nan', np.nan)
        dummies = pd.DataFrame(0, index=encoded_df.index, columns=[f"{col}_{cat}" for cat in categories])
        
        for idx, val in current_series.items():
            if pd.notna(val) and val in categories:
                dummies.loc[idx, f"{col}_{val}"] = 1
        
        encoded_df = encoded_df.drop(columns=[col])
        encoded_df = pd.concat([encoded_df, dummies], axis=1)
    
    return encoded_df

def build_target_variables(df, service_types):
    """构建目标变量：对于每个志愿服务类型，创建目标变量（1=想参与，0=不想参与或未提及）"""
    target_cols_dict = {}
    
    for service_type in service_types:
        target_col = f"target_{service_type}"
        target_values = np.zeros(len(df))
        
        # 1. 如果出现在“想参与”中 → 设为1
        if WANT_COL in df.columns:
            for idx, value in enumerate(df[WANT_COL]):
                if pd.notna(value) and isinstance(value, str) and str(value).strip() != '':
                    if service_type in str(value).split('┋'):
                        target_values[idx] = 1
        
        # 2. 如果出现在“最不想参与”中 → 强制设为0（覆盖）
        if NOT_WANT_COL in df.columns:
            for idx, value in enumerate(df[NOT_WANT_COL]):
                if pd.notna(value) and isinstance(value, str) and str(value).strip() != '':
                    if service_type in str(value).split('┋'):
                        target_values[idx] = 0
        
        target_cols_dict[target_col] = target_values
    
    target_df = pd.DataFrame(target_cols_dict, index=df.index)
    df = pd.concat([df, target_df], axis=1)
    return df, list(target_cols_dict.keys())

def preprocess_single_file(file_path, is_train=False):
    """预处理单个数据文件，使用预定义问卷选项"""
    print(f"\n{'='*80}")
    print(f"处理文件: {os.path.basename(file_path)}")
    print(f"{'='*80}")
    
    df = load_data(file_path)
    
    # 1. 处理多值特征
    print("\n正在处理多值特征...")
    
    if '兴趣爱好' in df.columns:
        df, _ = split_multi_value_feature(df, '兴趣爱好', INTEREST_OPTIONS, 'interest')
        print(f"  兴趣爱好: 拆分为 {len(INTEREST_OPTIONS)} 个特征")
    
    if '最希望得到的回报' in df.columns:
        df, _ = split_multi_value_feature(df, '最希望得到的回报', REWARD_OPTIONS, 'reward')
        print(f"  最希望得到的回报: 拆分为 {len(REWARD_OPTIONS)} 个特征")
    
    if NOT_WANT_COL in df.columns:
        df, _ = split_multi_value_feature(df, NOT_WANT_COL, SERVICE_TYPES, 'not_want')
        print(f"  最不想参与的志愿服务类型: 拆分为 {len(SERVICE_TYPES)} 个特征")
    
    # 2. 编码分类特征（使用预定义类别）
    print("\n正在编码分类特征...")
    df = encode_categorical_features(df, CATEGORICAL_COLUMNS)
    
    # 3. 构建目标变量
    print("\n正在构建目标变量...")
    if WANT_COL in df.columns or NOT_WANT_COL in df.columns:
        df, target_cols = build_target_variables(df, SERVICE_TYPES)
        print(f"  构建了 {len(target_cols)} 个目标变量")
    else:
        target_cols = []
    
    # 4. 删除不需要的列（✅ 关键修复：添加了两个原始多选列）
    columns_to_drop = [
        'ng',
        '所用时间',
        '来源',
        '想参与的志愿服务类型',      # ✅ 新增：防止残留
        '最不想参与的志愿服务类型'   # ✅ 新增：双重保险（虽然已被 split 删除）
    ]
    for col in columns_to_drop:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # 5. 填充 NaN 为 0（所有特征应为数值）
    df = df.fillna(0)
    
    # 6. 强制转换为 float
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)
    
    print(f"\n处理后数据形状: {df.shape}")
    feature_cols = [c for c in df.columns if not c.startswith('target_')]
    target_cols_now = [c for c in df.columns if c.startswith('target_')]
    print(f"特征列数: {len(feature_cols)}")
    print(f"目标变量列数: {len(target_cols_now)}")
    
    return df

def preprocess_all_files():
    """预处理所有数据文件"""
    train_path = "train_set.xlsx"
    test_files = {
        '无缺失': "test_set_无缺失.xlsx",
        '轻度缺失': "test_set_轻度缺失.xlsx",
        '中度缺失': "test_set_中度缺失.xlsx",
        '重度缺失': "test_set_重度缺失.xlsx"
    }
    
    print("="*80)
    print("开始预处理所有数据文件（使用问卷预定义选项）")
    print("="*80)
    
    # 处理训练集
    train_df = preprocess_single_file(train_path, is_train=True)
    
    # 处理测试集
    test_dfs = {}
    for name, path in test_files.items():
        if os.path.exists(path):
            test_dfs[name] = preprocess_single_file(path, is_train=False)
        else:
            print(f"⚠️ 警告：测试文件 {path} 不存在，跳过。")
    
    # 对齐列
    print("\n" + "="*80)
    print("对齐所有数据集的列...")
    print("="*80)
    
    train_feature_cols = [c for c in train_df.columns if not c.startswith('target_')]
    train_target_cols = [c for c in train_df.columns if c.startswith('target_')]
    
    print(f"训练集特征列数: {len(train_feature_cols)}")
    print(f"训练集目标变量列数: {len(train_target_cols)}")
    
    for name, test_df in test_dfs.items():
        test_feature_cols = [c for c in test_df.columns if not c.startswith('target_')]
        test_target_cols = [c for c in test_df.columns if c.startswith('target_')]
        
        missing_cols = set(train_feature_cols) - set(test_feature_cols)
        extra_cols = set(test_feature_cols) - set(train_feature_cols)
        
        if missing_cols:
            print(f"  {name}: 添加 {len(missing_cols)} 个缺失特征列（填充0）")
            for col in missing_cols:
                test_df[col] = 0
        
        if extra_cols:
            print(f"  {name}: 删除 {len(extra_cols)} 个多余特征列")
            test_df = test_df.drop(columns=list(extra_cols))
        
        # 重新排序：先特征，再目标
        final_cols = train_feature_cols
        if test_target_cols:
            final_cols = train_feature_cols + [c for c in test_target_cols if c in test_df.columns]
        test_df = test_df[final_cols]
        test_dfs[name] = test_df
    
    # 保存结果
    output_dir = "./独热编码数据/"
    os.makedirs(output_dir, exist_ok=True)
    
    train_output = os.path.join(output_dir, "train_set_独热编码.xlsx")
    train_df.to_excel(train_output, index=False)
    print(f"\n✅ 训练集已保存: {train_output} (形状: {train_df.shape})")
    
    for name, df in test_dfs.items():
        path = os.path.join(output_dir, f"test_set_{name}_独热编码.xlsx")
        df.to_excel(path, index=False)
        print(f"✅ 测试集({name})已保存: {path} (形状: {df.shape})")
    
    print("\n" + "="*80)
    print("✅ 数据预处理完成！所有数据已按问卷选项独热编码。")
    print("="*80)
    
    return train_df, test_dfs, train_feature_cols, train_target_cols

if __name__ == "__main__":
    train_df, test_dfs, feature_cols, target_cols = preprocess_all_files()