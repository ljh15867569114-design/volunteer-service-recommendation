import pandas as pd
import re
import os

# ========================
# 配置参数
# ========================
# 模式选择：'original' 使用原始训练集，'t_clean' 使用高置信样本池
MODE = 't_clean'  # 可选：'original' 或 't_clean'

# 原始数据文件（用于提取结构化特征）
ORIGINAL_TRAIN_FILE = "train_set.xlsx"  # 原始训练集（包含结构化特征）

# 高置信样本池相关文件
T_CLEAN_INDEX_FILE = "./高置信样本池结果/T_clean_索引列表.txt"  # 高置信样本索引列表

# 输出文件
if MODE == 't_clean':
    OUTPUT_FILE = "train_set_T_clean_描述性语句.xlsx"  # 高置信样本池的描述性语句
else:
    OUTPUT_FILE = "train_set_描述性语句.xlsx"  # 原始训练集的描述性语句

# ========================
# 辅助函数（已移除 IP 地区提取）
# ========================
def format_multiple_values(value, separator='┋', output_separator='、'):
    """格式化多选值，将分隔符转换为输出格式"""
    if pd.isna(value) or value == '' or value == '-1':
        return ''
    
    value_str = str(value)
    values = [v.strip() for v in value_str.split(separator) if v.strip() and v.strip() != '-1']
    return output_separator.join(values)

def format_time(time_str):
    """格式化时间"""
    if pd.isna(time_str) or time_str == '':
        return ''
    
    time_str = str(time_str)
    if '秒' in time_str:
        return f"所用时间为{time_str}"
    return f"所用时间为{time_str}秒"

def format_least_desired(value):
    """格式化最不想参与的志愿服务类型"""
    if pd.isna(value) or value == '' or str(value) == '-1':
        return '无'
    
    formatted = format_multiple_values(value)
    return formatted if formatted else '无'

# ========================
# 0. 根据模式加载数据
# ========================
print("="*80)
print(f"模式: {'高置信样本池 (T_clean)' if MODE == 't_clean' else '原始训练集'}")
print("="*80)

if MODE == 't_clean':
    # 模式1：使用高置信样本池
    print("\n读取高置信样本池索引...")
    try:
        # 读取索引列表
        with open(T_CLEAN_INDEX_FILE, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # 跳过注释行，提取索引
            indices = []
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#'):
                    try:
                        indices.append(int(line))
                    except ValueError:
                        continue
        
        print(f"✓ 已加载 {len(indices)} 个高置信样本索引")
        
        # 读取原始训练集
        print("\n读取原始训练集数据...")
        df_original = pd.read_excel(ORIGINAL_TRAIN_FILE, sheet_name='Sheet1')
        print(f"✓ 原始训练集样本数: {len(df_original)}")
        
        # 根据索引筛选高置信样本
        if max(indices) >= len(df_original):
            print(f"⚠️ 警告：索引超出范围，将过滤无效索引")
            indices = [idx for idx in indices if idx < len(df_original)]
        
        df = df_original.iloc[indices].reset_index(drop=True)
        print(f"✓ 筛选后样本数: {len(df)}")
        
    except FileNotFoundError as e:
        print(f"❌ 文件未找到: {e}")
        print(f"   请确保以下文件存在:")
        print(f"   - {T_CLEAN_INDEX_FILE}")
        print(f"   - {ORIGINAL_TRAIN_FILE}")
        exit(1)
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
else:
    # 模式2：使用原始训练集（保持原有功能）
    print("\n读取原始数据...")
    try:
        df = pd.read_excel(ORIGINAL_TRAIN_FILE, sheet_name='Sheet1')
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

# ========================
# 1. 数据基本信息
# ========================
print("\n" + "="*80)
print("数据基本信息...")
print("="*80)

print(f"✅ 数据加载成功")
print(f"   总样本数: {len(df)}")
print(f"   总列数: {len(df.columns)}")

# 显示列名
print(f"\n   数据列名:")
for i, col in enumerate(df.columns, 1):
    print(f"      {i}. {col}")

# 预览前3行（保留关键字段用于验证）
preview_cols = [col for col in ['年级', '专业', '想参与的志愿服务类型'] if col in df.columns]
if preview_cols:
    print(f"\n   前3行数据预览:")
    print(df[preview_cols].head(3))

# ========================
# 2. 生成描述性语句（不再包含地区信息）
# ========================
print("\n" + "="*80)
print("生成描述性语句...")
print("="*80)
descriptive_texts = []
for idx, row in df.iterrows():
    parts = []
    
    # 1. 年级
    if '年级' in df.columns:
        grade = row['年级']
        if not pd.isna(grade) and grade != '' and str(grade).strip() != '':
            parts.append(f"年级：{grade}")
        else:
            parts.append(f"年级：无")
    
    # 2. 专业
    if '专业' in df.columns:
        major = row['专业']
        if not pd.isna(major) and major != '' and str(major).strip() != '':
            parts.append(f"专业：{major}")
        else:
            parts.append(f"专业：无")
    
    # 3. 政治面貌
    if '政治面貌' in df.columns:
        political = row['政治面貌']
        if not pd.isna(political) and political != '' and str(political).strip() != '':
            parts.append(f"政治面貌：{political}")
        else:
            parts.append(f"政治面貌：无")
    
    # 4. 兴趣爱好
    if '兴趣爱好' in df.columns:
        hobbies = format_multiple_values(row['兴趣爱好'])
        if hobbies:
            parts.append(f"兴趣爱好：{hobbies}")
        else:
            parts.append(f"兴趣爱好：无")
    
    # 5. 空闲时间
    if '空余时间' in df.columns:
        free_time = row['空余时间']
        if not pd.isna(free_time) and free_time != '' and str(free_time).strip() != '':
            parts.append(f"空余时间：{free_time}")
        else:
            parts.append(f"空闲时间：无")
    
    # 6. 近两年参与志愿服务次数
    if '近两年参与志愿服务次数' in df.columns:
        frequency = row['近两年参与志愿服务次数']
        if not pd.isna(frequency) and frequency != '' and str(frequency).strip() != '':
            parts.append(f"近两年参与志愿服务次数：{frequency}")
        else:
            parts.append(f"近两年参与志愿服务次数：无")
    
    # 7. 过往参与志愿服务感受
    if '过往参与志愿服务感受' in df.columns:
        feeling = row['过往参与志愿服务感受']
        if not pd.isna(feeling) and feeling != '' and str(feeling).strip() != '':
            parts.append(f"过往参与志愿服务感受：{feeling}")
        else:
            parts.append(f"过往参与志愿服务感受：无")
    
    # 8. 最希望得到的回报
    if '最希望得到的回报' in df.columns:
        reward = format_multiple_values(row['最希望得到的回报'])
        if reward:
            parts.append(f"最希望得到的回报是：{reward}")
        else:
            parts.append(f"最希望得到的回报是：无")
    
    # 9. 想参与的志愿服务类型
    if '想参与的志愿服务类型' in df.columns:
        service_types = format_multiple_values(row['想参与的志愿服务类型'])
        if service_types:
            parts.append(f"想参与志愿服务类型为：{service_types}")
        else:
            parts.append(f"想参与志愿服务类型为：无")
    
    # 10. 未来参与志愿服务的意愿
    if '未来参与志愿服务意愿' in df.columns:
        willingness = row['未来参与志愿服务意愿']
        if not pd.isna(willingness) and willingness != '' and str(willingness).strip() != '':
            parts.append(f"未来参与志愿服务的意愿：{willingness}")
        else:
            parts.append(f"未来参与志愿服务的意愿：无")
    
    # 11. 对志愿服务的了解程度
    if '你认为你对志愿服务了解吗' in df.columns:
        understanding = row['你认为你对志愿服务了解吗']
        if not pd.isna(understanding) and understanding != '' and str(understanding).strip() != '':
            parts.append(f"对志愿服务的了解程度：{understanding}")
        else:
            parts.append(f"对志愿服务的了解程度：无")
    
    # 12. 受到外界的影响
    if '外界(比如家人、学校、同学、组织)对你参与志愿服务产生了什么影响' in df.columns:
        influence = row['外界(比如家人、学校、同学、组织)对你参与志愿服务产生了什么影响']
        if not pd.isna(influence) and influence != '' and str(influence).strip() != '':
            parts.append(f"受到外界的影响为：{influence}")
        else:
            parts.append(f"受到外界的影响为：无")
    
    # 13. 最不想参与的志愿服务类型
    if '最不想参与的志愿服务类型' in df.columns:
        least_desired = format_least_desired(row['最不想参与的志愿服务类型'])
        parts.append(f"最不想参与的志愿服务有：{least_desired}")
    
    # 连接所有部分，添加句号结尾
    descriptive_text = '，'.join(parts)
    if descriptive_text and not descriptive_text.endswith('。'):
        descriptive_text += '。'
    
    descriptive_texts.append(descriptive_text)
    
    # 进度显示
    if (idx + 1) % 100 == 0:
        print(f"   已处理 {idx + 1} / {len(df)} 条...")

print(f"✅ 描述性语句生成完成，共 {len(descriptive_texts)} 条")

# ========================
# 3. 验证和预览
# ========================
print("\n" + "="*80)
print("验证和预览...")
print("="*80)

# 显示前5条生成的描述性语句
print("\n前5条生成的描述性语句:")
for i, text in enumerate(descriptive_texts[:5], 1):
    print(f"\n{i}. {text}")

# 统计空语句和长度
empty_count = sum(1 for text in descriptive_texts if not text or text.strip() == '。')
lengths = [len(text) for text in descriptive_texts]
print(f"\n描述性语句质量统计:")
print(f"   空语句数量: {empty_count} {'⚠️ 警告' if empty_count > 0 else '✅ 正常'}")
print(f"   语句长度 - 最短: {min(lengths)} 字符")
print(f"   语句长度 - 最长: {max(lengths)} 字符")
print(f"   语句长度 - 平均: {sum(lengths)/len(lengths):.1f} 字符")

# ========================
# 4. 保存结果
# ========================
print("\n" + "="*80)
print("保存结果...")
print("="*80)

output_df = pd.DataFrame({
    '描述性语句': descriptive_texts
})

output_df.to_excel(OUTPUT_FILE, index=False, header=False)
print(f"✅ 描述性语句已保存至: {OUTPUT_FILE}")
print(f"   总样本数: {len(output_df)}")

# ========================
# 5. 对比验证（可选）
# ========================
if MODE == 'original':
    print("\n" + "="*80)
    print("对比验证（与原始描述性语句.xlsx对比）...")
    print("="*80)
    
    try:
        original_df = pd.read_excel("描述性语句.xlsx", header=None, names=['text'])
        print(f"✅ 原始描述性语句文件加载成功，共 {len(original_df)} 条")
        
        # 样本数对比
        print(f"\n样本数对比:")
        print(f"   原始文件: {len(original_df)} 条")
        print(f"   新生成文件: {len(output_df)} 条")
        if len(original_df) == len(output_df):
            print("   ✅ 样本数一致")
        else:
            print(f"   ⚠️ 样本数不一致（差异: {abs(len(original_df)-len(output_df))} 条）")
        
    except FileNotFoundError:
        print("   ⚠️ 未找到原始描述性语句.xlsx文件，跳过对比")
    except Exception as e:
        print(f"   ⚠️ 读取原始文件时出错: {e}")

print("\n" + "="*80)
if MODE == 't_clean':
    print("✅ 处理完成！已生成高置信样本池的描述性语句")
else:
    print("✅ 处理完成！已移除IP转地区的功能，其余逻辑保持不变")
print("="*80)
print(f"\n最终输出文件: {OUTPUT_FILE}")
print(f"文件格式: Excel单列（无表头）")
print(f"核心特征: 包含13个用户特征（不含地区信息）")
if MODE == 't_clean':
    print(f"样本来源: 高置信样本池 (T_clean)")