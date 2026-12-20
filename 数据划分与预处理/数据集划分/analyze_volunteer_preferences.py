import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ==============================
# 辅助函数
# ==============================

def format_multi(value, sep='┋'):
    """解析多选字段"""
    if pd.isna(value) or value in ['', 'nan', '-1']:
        return []
    return [v.strip() for v in str(value).split(sep) if v.strip()]

def _analyze_fields(data, fields, separator):
    """分析多选字段的频次和百分比"""
    result = {}
    total = len(data)
    for field, options in fields.items():
        counts = {opt: 0 for opt in options}
        for _, row in data.iterrows():
            if pd.isna(row.get(field)):
                continue
            val = str(row[field])
            if val in ['nan', '']:
                continue
            selected = [opt.strip() for opt in val.split(separator) if opt.strip()]
            for opt in selected:
                if opt in counts:
                    counts[opt] += 1
        result[field] = {
            opt: {
                'count': c,
                'percentage': round(c / total * 100, 2) if total > 0 else 0
            } for opt, c in counts.items()
        }
    return result

# ==============================
# 主分析函数
# ==============================

def analyze_professional_preferences(data_file):
    # 读取数据
    df = pd.read_excel(data_file)
    df.columns = df.columns.str.strip()

    # 分类定义（严格按问卷）
    professions = ['医学类', '理工科类', '文科类']
    grades = ['大一', '大二', '大三', '大四', '研究生']
    political_statuses = ['中共党员', '共青团员', '群众']
    free_time_levels = ['充足', '一般', '较少']

    separator = '┋'

    # ✅ 字段选项严格按问卷定义
    fields = {
        '兴趣爱好': ['社区服务', '学习与教育', '医疗服务', '户外活动',
                   '文化艺术', '体育运动', '编程实践'],
        '最希望得到的回报': ['加学分', '纪念品', '荣誉证书', '奖金', '技能提升',
                           '社会认可', '获得快乐', '交新朋友'],
        '想参与的志愿服务类型': ['社区服务', '教育支持', '环境保护', '健康与医疗',
                              '急救援助', '文化与艺术', '体育赛事'],
        '最不想参与的志愿服务类型': ['社区服务', '教育支持', '环境保护', '健康与医疗',
                                 '急救援助', '文化与艺术', '体育赛事']
    }

    results = {
        '专业统计': {},
        '专业+年级统计': {},
        '汇总信息': {
            '总样本数': len(df),
            '各专业样本数': {},
            '各年级样本数': {},
            '政治面貌分布': {},
            '空闲时间分布': {}
        },
        '行为交叉分析': {},
        '偏好一致性分析': {},
        '回避-偏好对比': {},
        '政治面貌影响': {},
        '时间-意愿匹配分析': {}
    }

    # --- 基础统计：专业 & 年级 ---
    for profession in professions:
        prof_data = df[df['专业'] == profession]
        total_count = len(prof_data)
        if total_count == 0:
            continue
        results['汇总信息']['各专业样本数'][profession] = total_count

        profession_results = {}
        for field, options in fields.items():
            counts = {option: 0 for option in options}
            for _, row in prof_data.iterrows():
                if pd.isna(row.get(field)):
                    continue
                val = str(row[field])
                if val in ['nan', '']:
                    continue
                selected = [opt.strip() for opt in val.split(separator) if opt.strip()]
                for opt in selected:
                    if opt in counts:
                        counts[opt] += 1
            percentages = {
                opt: {
                    'count': c,
                    'percentage': round(c / total_count * 100, 2)
                } for opt, c in counts.items()
            }
            profession_results[field] = percentages
        results['专业统计'][profession] = {
            'total_samples': total_count,
            'data': profession_results
        }

    for profession in professions:
        for grade in grades:
            data = df[(df['专业'] == profession) & (df['年级'] == grade)]
            n = len(data)
            if n == 0:
                continue
            key = f"{profession}_{grade}"
            results['专业+年级统计'][key] = {
                'total_samples': n,
                'profession': profession,
                'grade': grade,
                'data': _analyze_fields(data, fields, separator)
            }

    # 汇总信息补充
    for grade in grades:
        results['汇总信息']['各年级样本数'][grade] = len(df[df['年级'] == grade])
    for status in political_statuses:
        results['汇总信息']['政治面貌分布'][status] = len(df[df['政治面貌'] == status])
    for time in free_time_levels:
        results['汇总信息']['空闲时间分布'][time] = len(df[df['空余时间'] == time])

    # ================================
    # 新增分析 1：行为交叉分析
    # ================================
    freq_map = {'5次以上': 3, '3-5次': 2, '1-2次': 1}
    feeling_map = {'较好': 3, '一般': 2, '较差': 1}
    willingness_map = {'非常愿意': 3, '愿意': 2, '不愿意': 1}

    behavior_stats = {}
    for freq in ['5次以上', '3-5次', '1-2次']:
        subset = df[df['近两年参与志愿服务次数'] == freq]
        if len(subset) == 0:
            continue
        avg_feeling = subset['过往参与志愿服务感受'].map(feeling_map).mean()
        avg_willingness = subset['未来参与志愿服务意愿'].map(willingness_map).mean()
        behavior_stats[freq] = {
            '样本数': len(subset),
            '平均感受评分': round(avg_feeling, 2) if not np.isnan(avg_feeling) else 0,
            '平均意愿评分': round(avg_willingness, 2) if not np.isnan(avg_willingness) else 0
        }
    results['行为交叉分析'] = behavior_stats

    # ================================
    # 新增分析 2：偏好一致性
    # ================================
    consistency_results = {}
    # ✅ 志愿服务类型 → 兴趣爱好的映射（严格按语义）
    service_to_interest = {
        '社区服务': '社区服务',
        '教育支持': '学习与教育',
        '健康与医疗': '医疗服务',
        '文化与艺术': '文化艺术',
        '体育赛事': '体育运动',
        '急救援助': '户外活动',      # 急救/救援常属户外场景
        '环境保护': '户外活动'       # 环保活动多在户外
    }

    for profession in professions:
        prof_df = df[df['专业'] == profession]
        match_count = 0
        total_valid = 0
        for _, row in prof_df.iterrows():
            interests = set(format_multi(row.get('兴趣爱好', ''), separator))
            services = set(format_multi(row.get('想参与的志愿服务类型', ''), separator))
            if not interests or not services:
                continue
            total_valid += 1
            matched = any(
                interest == service_to_interest.get(service)
                for service in services
                for interest in interests
            )
            if matched:
                match_count += 1
        consistency = round(match_count / total_valid * 100, 2) if total_valid > 0 else 0
        consistency_results[profession] = {
            '有效样本数': total_valid,
            '偏好一致率': consistency
        }
    results['偏好一致性分析'] = consistency_results

    # ================================
    # 新增分析 3：回避 vs 偏好对比
    # ================================
    avoid_vs_prefer = {}
    for profession in professions:
        pref_data = results['专业统计'][profession]['data']['想参与的志愿服务类型']
        avoid_data = results['专业统计'][profession]['data']['最不想参与的志愿服务类型']
        top_pref = max(pref_data.items(), key=lambda x: x[1]['percentage'])[0]
        top_avoid = max(avoid_data.items(), key=lambda x: x[1]['percentage'])[0]
        avoid_vs_prefer[profession] = {
            '最想参与': top_pref,
            '最不想参与': top_avoid,
            '是否冲突': top_pref == top_avoid
        }
    results['回避-偏好对比'] = avoid_vs_prefer

    # ================================
    # 新增分析 4：政治面貌影响
    # ================================
    political_impact = {}
    for status in political_statuses:
        sub = df[df['政治面貌'] == status]
        if len(sub) == 0:
            continue
        avg_willing = sub['未来参与志愿服务意愿'].map(willingness_map).mean()
        avg_freq_score = sub['近两年参与志愿服务次数'].map(freq_map).mean()
        political_impact[status] = {
            '样本数': len(sub),
            '平均参与频率评分': round(avg_freq_score, 2) if not np.isnan(avg_freq_score) else 0,
            '平均意愿评分': round(avg_willing, 2) if not np.isnan(avg_willing) else 0
        }
    results['政治面貌影响'] = political_impact

    # ================================
    # 新增分析 5：时间-意愿匹配
    # ================================
    time_willing_match = {}
    time_map = {'充足': 3, '一般': 2, '较少': 1}
    for time_level in free_time_levels:
        sub = df[df['空余时间'] == time_level]
        if len(sub) == 0:
            continue
        avg_time_score = time_map[time_level]
        avg_willing_score = sub['未来参与志愿服务意愿'].map(willingness_map).mean()
        gap = avg_willing_score - avg_time_score
        time_willing_match[time_level] = {
            '样本数': len(sub),
            '意愿-时间差距': round(gap, 2) if not np.isnan(gap) else 0
        }
    results['时间-意愿匹配分析'] = time_willing_match

    return results

# ==============================
# 输出与可视化函数
# ==============================

def print_statistics(results):
    print(f"\n{'='*80}")
    print("【基础统计】汇总信息")
    print(f"{'='*80}")
    print(f"总样本数: {results['汇总信息']['总样本数']}")

    print("\n各专业样本数:")
    for k, v in results['汇总信息']['各专业样本数'].items():
        print(f"  {k}: {v}人")

    print("\n各年级样本数:")
    for k, v in results['汇总信息']['各年级样本数'].items():
        print(f"  {k}: {v}人")

    print("\n政治面貌分布:")
    for k, v in results['汇总信息']['政治面貌分布'].items():
        print(f"  {k}: {v}人")

    print("\n空闲时间分布:")
    for k, v in results['汇总信息']['空闲时间分布'].items():
        print(f"  {k}: {v}人")

    print(f"\n{'='*80}")
    print("【按专业统计】Top 3 选项")
    print(f"{'='*80}")
    for prof, data in results['专业统计'].items():
        print(f"\n{prof} (N={data['total_samples']}):")
        for field in ['想参与的志愿服务类型', '最不想参与的志愿服务类型']:
            stats = data['data'][field]
            top3 = sorted(stats.items(), key=lambda x: x[1]['percentage'], reverse=True)[:3]
            print(f"  {field}:")
            for opt, val in top3:
                if val['count'] > 0:
                    print(f"    - {opt}: {val['percentage']}% ({val['count']})")


def print_extended_statistics(results):
    print(f"\n{'='*80}")
    print("【新增分析】行为交叉分析（参与频率 vs 感受 vs 意愿）")
    print(f"{'='*80}")
    for freq, stats in results['行为交叉分析'].items():
        print(f"  {freq}: 样本{stats['样本数']}人 | 感受{stats['平均感受评分']} | 意愿{stats['平均意愿评分']}")

    print(f"\n{'='*80}")
    print("【新增分析】偏好一致性（兴趣 vs 志愿类型）")
    print(f"{'='*80}")
    for prof, stats in results['偏好一致性分析'].items():
        print(f"  {prof}: 一致率 {stats['偏好一致率']}% (基于{stats['有效样本数']}人)")

    print(f"\n{'='*80}")
    print("【新增分析】回避 vs 偏好冲突")
    print(f"{'='*80}")
    for prof, comp in results['回避-偏好对比'].items():
        conflict = "⚠️ 冲突" if comp['是否冲突'] else "✅ 不冲突"
        print(f"  {prof}: 最想={comp['最想参与']} | 最不想={comp['最不想参与']} | {conflict}")

    print(f"\n{'='*80}")
    print("【新增分析】政治面貌对志愿行为的影响")
    print(f"{'='*80}")
    for status, impact in results['政治面貌影响'].items():
        print(f"  {status}: 频率评分{impact['平均参与频率评分']} | 意愿评分{impact['平均意愿评分']}")

    print(f"\n{'='*80}")
    print("【新增分析】空闲时间 vs 参与意愿匹配度")
    print(f"{'='*80}")
    for time, match in results['时间-意愿匹配分析'].items():
        gap = match['意愿-时间差距']
        direction = "意愿高于时间" if gap > 0 else ("意愿低于时间" if gap < 0 else "完全匹配")
        print(f"  {time}: 差距 {gap:+.2f} → {direction}")


def create_visualization(results):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('志愿服务偏好分析（按专业）', fontsize=16)

    fields_to_plot = ['想参与的志愿服务类型', '最不想参与的志愿服务类型']
    positions = [(0, 0), (0, 1)]

    for idx, field in enumerate(fields_to_plot):
        ax = axes[positions[idx]]
        data_for_plot = {}
        for prof in ['医学类', '理工科类', '文科类']:
            if prof in results['专业统计']:
                stats = results['专业统计'][prof]['data'][field]
                data_for_plot[prof] = [stats[opt]['percentage'] for opt in stats]

        labels = list(results['专业统计']['医学类']['data'][field].keys())
        x = np.arange(len(labels))
        width = 0.25

        for i, (prof, percents) in enumerate(data_for_plot.items()):
            ax.bar(x + i * width, percents, width, label=prof)

        ax.set_title(field)
        ax.set_xticks(x + width)
        ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.legend()
        ax.set_ylabel('百分比 (%)')

    # 行为交叉分析
    ax = axes[1, 0]
    freqs = list(results['行为交叉分析'].keys())
    feelings = [results['行为交叉分析'][f]['平均感受评分'] for f in freqs]
    ax.bar(freqs, feelings, color='skyblue')
    ax.set_title('参与频率 vs 平均感受')
    ax.set_ylabel('感受评分 (1-3)')

    # 政治面貌影响
    ax = axes[1, 1]
    statuses = list(results['政治面貌影响'].keys())
    willingness = [results['政治面貌影响'][s]['平均意愿评分'] for s in statuses]
    ax.bar(statuses, willingness, color='lightgreen')
    ax.set_title('政治面貌 vs 平均意愿')
    ax.set_ylabel('意愿评分 (1-3)')
    plt.xticks(rotation=30)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('volunteer_analysis_main.png', dpi=150, bbox_inches='tight')
    print("✅ 主图表已保存为 volunteer_analysis_main.png")


def create_comparison_chart(results):
    try:
        from math import pi
    except ImportError:
        print("⚠️ 未安装 math.pi，跳过雷达图")
        return

    plt.rcParams['font.sans-serif'] = ['SimHei']

    # ✅ 严格使用问卷中的7个志愿类型名称
    categories = ['社区服务', '教育支持', '环境保护', '健康与医疗', '急救援助', '文化与艺术', '体育赛事']
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for profession in ['医学类', '理工科类', '文科类']:
        if profession not in results['专业统计']:
            continue
        pref = [results['专业统计'][profession]['data']['想参与的志愿服务类型'][cat]['percentage'] for cat in categories]
        avoid = [results['专业统计'][profession]['data']['最不想参与的志愿服务类型'][cat]['percentage'] for cat in categories]
        pref += pref[:1]
        avoid += avoid[:1]

        ax.plot(angles, pref, linewidth=2, linestyle='solid', label=f'{profession} 偏好')
        ax.fill(angles, pref, alpha=0.1)
        ax.plot(angles, avoid, linewidth=2, linestyle='dashed', label=f'{profession} 回避')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 100)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.title('各专业志愿服务偏好 vs 回避（雷达图）')
    plt.tight_layout()
    plt.savefig('preference_vs_avoidance_radar.png', dpi=150, bbox_inches='tight')
    print("✅ 雷达图已保存为 preference_vs_avoidance_radar.png")


def export_to_excel(results):
    with pd.ExcelWriter('volunteer_analysis_detailed.xlsx', engine='openpyxl') as writer:
        # 汇总信息
        summary = {'类别': [], '子类': [], '数量': []}
        for k, v in results['汇总信息'].items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    summary['类别'].append(k)
                    summary['子类'].append(sub_k)
                    summary['数量'].append(sub_v)
        pd.DataFrame(summary).to_excel(writer, sheet_name='汇总信息', index=False)

        # 专业统计
        for prof in ['医学类', '理工科类', '文科类']:
            if prof in results['专业统计']:
                data = results['专业统计'][prof]['data']
                for field, stats in data.items():
                    df_field = pd.DataFrame([
                        {'选项': opt, '人数': v['count'], '百分比': v['percentage']}
                        for opt, v in stats.items()
                    ])
                    sheet_name = f"{prof}_{field[:20]}"
                    df_field.to_excel(writer, sheet_name=sheet_name, index=False)

        # 新增分析
        new_analyses = [
            ('行为交叉分析', results['行为交叉分析']),
            ('偏好一致性分析', results['偏好一致性分析']),
            ('回避-偏好对比', results['回避-偏好对比']),
            ('政治面貌影响', results['政治面貌影响']),
            ('时间-意愿匹配分析', results['时间-意愿匹配分析'])
        ]

        for name, data in new_analyses:
            if isinstance(data, dict) and data:
                df_new = pd.DataFrame(data).T
                df_new.index.name = '分组'
                df_new.to_excel(writer, sheet_name=name[:30], index=True)

    print("✅ 详细结果已导出为 volunteer_analysis_detailed.xlsx")


# ==============================
# 主程序
# ==============================

if __name__ == "__main__":
    excel_file = "original_data.xlsx"

    try:
        print("正在读取和分析数据...")
        results = analyze_professional_preferences(excel_file)

        print_statistics(results)
        print_extended_statistics(results)

        create_visualization(results)
        export_to_excel(results)
        create_comparison_chart(results)

        print(f"\n✅ 分析完成！共处理 {results['汇总信息']['总样本数']} 条记录。")
        print("📊 图表和Excel文件已生成在当前目录。")

    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 '{excel_file}'")
        print("请确保 original_data.xlsx 在当前目录中")
    except Exception as e:
        print(f"💥 处理过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()