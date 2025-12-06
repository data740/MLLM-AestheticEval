import pandas as pd
import numpy as np

def read_correlation_matrix(file_path):
    """读取相关系数矩阵CSV文件"""
    df = pd.read_csv(file_path)
    df.set_index(df.columns[0], inplace=True)
    df = df.astype(float)
    return df

def calculate_group_avg_correlation(matrix, group_vars):
    """计算组内平均相关性，排除对角线"""
    if len(group_vars) <= 1:
        return None, None
    
    group_matrix = matrix.loc[group_vars, group_vars]
    mask = np.ones(group_matrix.shape, dtype=bool)
    np.fill_diagonal(mask, False)
    non_diag_values = group_matrix.values[mask]
    
    if len(non_diag_values) > 0:
        avg_corr = non_diag_values.mean()
        max_corr = non_diag_values.max()
        return avg_corr, max_corr
    
    return None, None

def analyze_correlation_matrix(df):
    """分析相关系数矩阵"""
    print("===== 相关性矩阵分析结果 =====")
    print(f"矩阵大小: {df.shape}")
    print(f"变量总数: {len(df.columns)}")
    print()
    
    # 获取所有变量名
    all_vars = df.columns.tolist()
    
    # 分组变量
    overall_score_by_subitem_vars = [var for var in all_vars if "overall_score_by_subitem" in var]
    overall_score_only_vars = [var for var in all_vars if "overall_score_only" in var and "by_subitem" not in var]
    subitem_vars = [var for var in all_vars if var.startswith("subitem_")]
    
    print("变量分组统计:")
    print(f"- overall_score_by_subitem 组: {len(overall_score_by_subitem_vars)} 个变量")
    print(f"- overall_score_only 组: {len(overall_score_only_vars)} 个变量")
    print(f"- subitem 组: {len(subitem_vars)} 个变量")
    print()
    
    # 1. 各组内部平均相关性分析 (已排除对角线)
    print("1. 各组内部相关性分析 (已排除对角线):")
    print("-" * 40)
    
    groups = {
        "overall_score_by_subitem": overall_score_by_subitem_vars,
        "overall_score_only": overall_score_only_vars,
        "subitem": subitem_vars
    }
    
    group_avgs = {}
    group_maxs = {}
    
    for group_name, group_vars in groups.items():
        group_avg, group_max = calculate_group_avg_correlation(df, group_vars)
        if group_avg is not None and group_max is not None:
            group_avgs[group_name] = group_avg
            group_maxs[group_name] = group_max
            print(f"{group_name} 组:")
            print(f"  - 平均相关性: {group_avg:.6f}")
            print(f"  - 最高相关性: {group_max:.6f}")
        else:
            print(f"{group_name} 组内变量数量不足，无法计算组内相关性")
    
    # 最大组内相关性分析
    if group_avgs and group_maxs:
        max_avg_group = max(group_avgs.items(), key=lambda x: x[1])
        min_avg_group = min(group_avgs.items(), key=lambda x: x[1])
        max_corr_group = max(group_maxs.items(), key=lambda x: x[1])
        
    
    print()
    
    # 2. 跨组相关性分析 (已排除对角线)
    print("2. 跨组相关性分析 (已排除对角线):")
    print("-" * 40)
    
    group_pairs = [
        ("overall_score_by_subitem", "overall_score_only", overall_score_by_subitem_vars, overall_score_only_vars),
        ("overall_score_by_subitem", "subitem", overall_score_by_subitem_vars, subitem_vars),
        ("overall_score_only", "subitem", overall_score_only_vars, subitem_vars)
    ]
    
    for group1_name, group2_name, group1_vars, group2_vars in group_pairs:
        if group1_vars and group2_vars:
            cross_matrix = df.loc[group1_vars, group2_vars]
            cross_avg = cross_matrix.values.mean()
            cross_max = cross_matrix.values.max()
            
            print(f"{group1_name} vs {group2_name}:")
            print(f"  - 平均相关性: {cross_avg:.6f}")
            print(f"  - 最大相关性: {cross_max:.6f}")
        else:
            print(f"无法计算 {group1_name} vs {group2_name} 的相关性")
    
    print()

# 主程序
if __name__ == "__main__":
    file_path = "correlation_matrix.csv"
    
    try:
        df = read_correlation_matrix(file_path)
        analyze_correlation_matrix(df)
    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
    except Exception as e:
        print(f"处理文件时出错: {e}")