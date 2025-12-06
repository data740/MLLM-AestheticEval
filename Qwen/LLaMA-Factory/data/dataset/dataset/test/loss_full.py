import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. 读取两个CSV文件
ans_df = pd.read_csv('ans/ans.csv')
#predict_df = pd.read_csv('analyse/Qwen2.5VL-7B/VIT+adaptor/overall_score/predict.csv')
predict_df = pd.read_csv('analyse/Qwen2.5VL-7B/VIT+adaptor/full_label_one/predict.csv')

# 2. 确保两个DataFrame的行顺序一致，按image列排序
ans_df = ans_df.sort_values('image').reset_index(drop=True)
predict_df = predict_df.sort_values('image').reset_index(drop=True)

# 3. 定义评分列
score_columns = ['overall_score', 'aesthetic_score', 'composition_score', 
                 'color_score', 'creativity_score', 'emotional_score']

# 4. 处理predict_df中的空值[1,8](@ref)
print("正在处理空值...")
print(f"处理前predict_df空值统计:")
print(predict_df[score_columns].isnull().sum())

# 方法1: 直接删除包含空值的行（谨慎使用，会减少数据量）
predict_df = predict_df.dropna(subset=score_columns)

# 方法2: 填充空值（更推荐，可以保留更多数据）[1](@ref)
# 使用列的均值填充空值
# for col in score_columns:
#     if col in predict_df.columns:
#         if predict_df[col].isnull().sum() > 0:
#             col_mean = predict_df[col].mean()
#             predict_df[col].fillna(col_mean, inplace=True)
#             print(f"列 '{col}' 中的空值已用均值 {col_mean:.4f} 填充")

print(f"处理后predict_df空值统计:")
print(predict_df[score_columns].isnull().sum())

# 5. 合并两个DataFrame，确保只处理共有的image[7](@ref)
merged_df = pd.merge(ans_df, predict_df, on='image', suffixes=('_true', '_pred'))

# 更新列名
score_columns_true = [f"{col}_true" for col in score_columns]
score_columns_pred = [f"{col}_pred" for col in score_columns]

print(f"合并后数据量: {len(merged_df)} 行")

# 6. 计算每个评分列的差异统计（确保没有空值参与计算）
results = {}
for i, col in enumerate(score_columns):
    true_col = f"{col}_true"
    pred_col = f"{col}_pred"
    
    # 确保两个DataFrame都有该列[3](@ref)
    if true_col not in merged_df.columns or pred_col not in merged_df.columns:
        print(f"Warning: {col} 列在合并后的DataFrame中不存在")
        continue
    
    # 获取非空值索引[8](@ref)
    valid_idx = merged_df[[true_col, pred_col]].notnull().all(axis=1)
    valid_true = merged_df.loc[valid_idx, true_col]
    valid_pred = merged_df.loc[valid_idx, pred_col]
    
    if len(valid_true) == 0 or len(valid_pred) == 0:
        print(f"Warning: {col} 列没有有效数据用于计算")
        continue
    
    # 计算差异
    diff = valid_pred - valid_true
    abs_diff = np.abs(diff)
    
    # 计算各种统计指标
    results[col] = {
        'mean_diff': diff.mean(),
        'std_diff': diff.std(),
        'mean_abs_diff': abs_diff.mean(),
        'std_abs_diff': abs_diff.std(),
        'max_abs_diff': abs_diff.max(),
        'min_diff': diff.min(),
        'max_diff': diff.max(),
        'correlation': valid_true.corr(valid_pred),
        'r2_score': r2_score(valid_true, valid_pred),
        'mse': mean_squared_error(valid_true, valid_pred),
        'mae': mean_absolute_error(valid_true, valid_pred),
        'valid_samples': len(valid_true)  # 添加有效样本数
    }

# 7. 打印统计结果
print("=" * 60)
print("Fine-tuning Evaluation Report")
print("=" * 60)

for col, stats_dict in results.items():
    print(f"\n{col} score difference statistics:")
    print(f"  有效样本数量: {stats_dict['valid_samples']}")
    print(f"  平均差异: {stats_dict['mean_diff']:.4f}")
    print(f"  差异标准差: {stats_dict['std_diff']:.4f}")
    print(f"  平均绝对差异: {stats_dict['mean_abs_diff']:.4f}")
    print(f"  绝对差异标准差: {stats_dict['std_abs_diff']:.4f}")
    print(f"  最大绝对差异: {stats_dict['max_abs_diff']:.4f}")
    print(f"  最小差异: {stats_dict['min_diff']:.4f}")
    print(f"  最大差异: {stats_dict['max_diff']:.4f}")
    print(f"  相关系数: {stats_dict['correlation']:.4f}")
    print(f"  R² 分数: {stats_dict['r2_score']:.4f}")
    print(f"  均方误差: {stats_dict['mse']:.4f}")
    print(f"  平均绝对误差: {stats_dict['mae']:.4f}")
    print("-" * 40)

# 8. 创建可视化图表 - 使用英文
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for i, col in enumerate(score_columns):
    if i >= len(axes):
        break
        
    true_col = f"{col}_true"
    pred_col = f"{col}_pred"
    
    if true_col not in merged_df.columns or pred_col not in merged_df.columns:
        continue
    
    # 获取非空值
    valid_idx = merged_df[[true_col, pred_col]].notnull().all(axis=1)
    valid_true = merged_df.loc[valid_idx, true_col]
    valid_pred = merged_df.loc[valid_idx, pred_col]
    
    if len(valid_true) == 0:
        continue
        
    # 散点图：预测值 vs 真实值
    axes[i].scatter(valid_true, valid_pred, alpha=0.6)
    
    # 添加理想线（y=x）
    min_val = min(valid_true.min(), valid_pred.min())
    max_val = max(valid_true.max(), valid_pred.max())
    axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    
    # 设置标题和标签 (英文)
    axes[i].set_title(f'{col} Comparison (n={len(valid_true)})')
    axes[i].set_xlabel('True Score')
    axes[i].set_ylabel('Predicted Score')
    
    # 添加相关系数文本
    r = results[col]['correlation']
    axes[i].text(0.05, 0.95, f'r = {r:.3f}', transform=axes[i].transAxes, 
                bbox=dict(facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('analyse/Qwen2.5VL-7B/VIT+adaptor/full_label_one/score_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 9. 创建差异分布图 - 使用英文
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for i, col in enumerate(score_columns):
    if i >= len(axes):
        break
        
    true_col = f"{col}_true"
    pred_col = f"{col}_pred"
    
    if true_col not in merged_df.columns or pred_col not in merged_df.columns:
        continue
    
    # 获取非空值并计算差异
    valid_idx = merged_df[[true_col, pred_col]].notnull().all(axis=1)
    valid_true = merged_df.loc[valid_idx, true_col]
    valid_pred = merged_df.loc[valid_idx, pred_col]
    
    if len(valid_true) == 0:
        continue
        
    diff = valid_pred - valid_true
    
    # 绘制差异直方图
    axes[i].hist(diff, bins=30, alpha=0.7, edgecolor='black')
    
    # 设置标题和标签 (英文)
    axes[i].set_title(f'{col} Difference Distribution (n={len(diff)})')
    axes[i].set_xlabel('Predicted - True')
    axes[i].set_ylabel('Frequency')
    
    # 添加平均差异线
    mean_diff = results[col]['mean_diff']
    axes[i].axvline(mean_diff, color='red', linestyle='--', 
                   label=f'Mean difference: {mean_diff:.3f}')
    axes[i].legend()

plt.tight_layout()
plt.savefig('analyse/Qwen2.5VL-7B/VIT+adaptor/full_label_one/difference_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 10. 创建整体性能汇总表
summary_df = pd.DataFrame.from_dict(results, orient='index')
summary_df = summary_df[['valid_samples', 'mean_abs_diff', 'mse', 'mae', 'correlation', 'r2_score']]
summary_df.columns = ['Valid Samples', 'Mean Absolute Diff', 'MSE', 'MAE', 'Correlation', 'R² Score']

print("=" * 60)
print("Overall Performance Summary")
print("=" * 60)
print(summary_df.round(4))

# 11. 保存处理后的数据（可选）
#merged_df.to_csv('analyse/Qwen2.5VL-7B/adaptor/overall_score/cleaned_predictions.csv', index=False)
#print(f"\n处理后的数据已保存到: analyse/Qwen2.5VL-7B/adaptor/overall_score/cleaned_predictions.csv")