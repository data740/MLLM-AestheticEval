import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置字体避免中文乱码
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_process_data():
    """加载并处理三个文件夹中的数据"""
    
    # 定义文件路径和新名称映射
    paths = {
        'Multi-Granularity Supervision': 'full_label_one/predict.csv',
        'Overall_score_only': 'overall_score/predict.csv',
        'Subitem_only': 'son/predict.csv'
    }
    
    # 原始名称到新名称的映射
    name_mapping = {
        'overall_score_by_subitem': 'Multi-Granularity Supervision',
        'overall_score_only': 'Overall_score_only',
        'subitem': 'Subitem_only'
    }
    
    dataframes = {}
    
    # 读取每个CSV文件
    for new_name, path in paths.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            # 为每个数据框的分数列添加前缀以避免列名冲突
            score_columns = [col for col in df.columns if col != 'image']
            # 使用新名称作为前缀
            rename_dict = {col: f"{new_name}_{col}" for col in score_columns}
            df_renamed = df.rename(columns=rename_dict)
            dataframes[new_name] = df_renamed
            print(f"Loaded {new_name}: {df.shape}")
        else:
            print(f"Warning: File {path} does not exist")
            return None
    
    # 合并数据
    merged_df = None
    for name, df in dataframes.items():
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on='image', how='outer')
    
    return merged_df

def create_grouped_heatmap(corr_matrix):
    """创建分组热力图（无标题和下方标注）"""
    
    # 重新排列矩阵，按训练方式分组（使用新名称）
    methods = ['Multi-Granularity Supervision', 'Overall_score_only', 'Subitem_only']
    new_order = []
    
    for method in methods:
        method_cols = [col for col in corr_matrix.columns if col.startswith(method)]
        new_order.extend(method_cols)
    
    # 重新排序相关性矩阵
    grouped_matrix = corr_matrix.loc[new_order, new_order]
    
    # 创建图形，调整尺寸（去掉标题和标注区域后可以减小高度）
    fig, ax_heatmap = plt.subplots(figsize=(18, 16))  # 减小总高度
    
    # 使用离散颜色映射，提高区分度
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#FFF9C4', '#FFEB3B', '#FFC107', '#FF9800', '#F57C00', 
              '#EF6C00', '#E65100', '#D84315', '#C62828', '#B71C1C']
    n_bins = 10
    cmap = LinearSegmentedColormap.from_list("high_contrast", colors, N=n_bins)
    
    # 创建热力图
    sns.heatmap(grouped_matrix, 
                annot=True, 
                fmt='.3f',
                cmap=cmap,
                vmin=0.8, vmax=1.0,
                center=0.9,
                square=True,
                cbar_kws={'shrink': 0.8, 'label': 'Correlation Coefficient'},
                ax=ax_heatmap,
                annot_kws={'size': 9})
    
    # 计算每个方法组的边界
    n_mgs = len([col for col in grouped_matrix.columns if col.startswith('Multi-Granularity Supervision')])
    n_os = len([col for col in grouped_matrix.columns if col.startswith('Overall_score_only')])
    
    # 绘制分组线（保留这部分）
    ax_heatmap.axhline(y=n_mgs, color='black', linewidth=2)
    ax_heatmap.axhline(y=n_mgs+n_os, color='black', linewidth=2)
    ax_heatmap.axvline(x=n_mgs, color='black', linewidth=2)
    ax_heatmap.axvline(x=n_mgs+n_os, color='black', linewidth=2)
    
    # 调整标签
    ax_heatmap.set_xticklabels(ax_heatmap.get_xticklabels(), rotation=45, ha='right', fontsize=10)
    ax_heatmap.set_yticklabels(ax_heatmap.get_yticklabels(), rotation=0, fontsize=10)
    
    # 移除了标题和下方标注的添加代码
    
    plt.tight_layout()
    
    return fig, ax_heatmap, grouped_matrix
    
def main():
    """主函数"""
    
    print("Loading and processing data...")
    
    # 加载和处理数据
    merged_df = load_and_process_data()
    
    if merged_df is None:
        print("Error: Data loading failed!")
        return
    
    print(f"Data shape: {merged_df.shape}")
    
    # 选择所有包含'score'的列
    score_columns = [col for col in merged_df.columns if 'score' in col.lower()]
    score_data = merged_df[score_columns]
    
    # 计算相关性矩阵
    correlation_matrix = score_data.corr(method='pearson')
    
    print("Correlation matrix calculated")
    print(f"Matrix shape: {correlation_matrix.shape}")
    
    # 创建分组热力图
    print("Creating grouped heatmap...")
    fig, ax, grouped_matrix = create_grouped_heatmap(correlation_matrix)
    
    # 保存热力图
    plt.savefig('correlation_heatmap_grouped.png', dpi=300, bbox_inches='tight')
    plt.savefig('correlation_heatmap_grouped.pdf', bbox_inches='tight')
    print("Heatmap saved as 'correlation_heatmap_grouped.png' and 'correlation_heatmap_grouped.pdf'")
    
    # 保存相关性矩阵
    grouped_matrix.to_csv('correlation_matrix.csv', index=True, encoding='utf-8')
    print("Correlation matrix saved as 'correlation_matrix.csv'")
    
    # 显示图形
    plt.show()
    
    print("\nAll tasks completed!")

if __name__ == "__main__":
    main()