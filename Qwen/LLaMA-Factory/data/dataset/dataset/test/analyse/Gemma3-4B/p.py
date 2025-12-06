import pandas as pd
from scipy.stats import pearsonr
import numpy as np
import os

def load_and_validate_data(file_path):
    """
    加载CSV文件并验证必要列是否存在。
    """
    try:
        if not os.path.exists(file_path):
            print(f"警告: 文件 {file_path} 不存在。")
            return None
            
        data = pd.read_csv(file_path)
        required_columns = ['overall_score', 'color_score', 'creativity_score', 'emotional_score']
        missing_cols = [col for col in required_columns if col not in data.columns]
        if missing_cols:
            print(f"警告: 文件 {file_path} 缺少列: {missing_cols}")
            return None
            
        print(f"成功加载 {file_path}，共 {len(data)} 行数据。")
        return data
    except Exception as e:
        print(f"加载文件 {file_path} 时出错: {e}")
        return None

def calculate_correlation(score1, score2, method_name, pair_name):
    """
    计算两个分数的皮尔逊相关性。
    """
    # 数据清理：移除NaN值
    valid_mask = ~(np.isnan(score1) | np.isnan(score2))
    score1_clean = score1[valid_mask]
    score2_clean = score2[valid_mask]
    
    if len(score1_clean) < 3:
        print(f"警告: {method_name} - {pair_name} 数据点不足（少于3个），无法计算相关性。")
        return {
            'Method': method_name,
            'Score_Pair': pair_name,
            'Correlation_Coefficient_r': 'N/A',
            'P_Value': 'N/A',
            'Valid_Pairs': len(score1_clean),
            'Note': 'Insufficient data points'
        }
    
    try:
        corr, p_value = pearsonr(score1_clean, score2_clean)
        return {
            'Method': method_name,
            'Score_Pair': pair_name,
            'Correlation_Coefficient_r': round(corr, 4),
            'P_Value': round(p_value, 6),
            'Valid_Pairs': len(score1_clean),
            'Note': 'Success'
        }
    except Exception as e:
        print(f"计算 {method_name} - {pair_name} 相关性时出错: {e}")
        return {
            'Method': method_name,
            'Score_Pair': pair_name,
            'Correlation_Coefficient_r': 'Error',
            'P_Value': 'Error',
            'Valid_Pairs': len(score1_clean),
            'Note': str(e)
        }

def main():
    # 定义输入文件路径
    input_files = {
        'Full_Label_(6_dialogs)': 'full_label/predict.csv',
        'One_Dialog_Label': 'full_label_one/predict.csv',
        'Overall_Score_Only': 'overall_score/predict.csv'
    }
    
    results = []
    
    print("开始处理输入文件...")
    
    # 处理所有三个文件
    for method_name, file_path in input_files.items():
        print(f"\n处理文件: {method_name} <- {file_path}")
        data = load_and_validate_data(file_path)
        
        if data is not None:
            # 计算总分与色彩分的相关性
            overall_color_result = calculate_correlation(
                data['overall_score'].values,
                data['color_score'].values,
                method_name,
                'Overall_vs_Color'
            )
            results.append(overall_color_result)
            
            # 计算创意分与情感分的相关性
            creative_emotional_result = calculate_correlation(
                data['creativity_score'].values,
                data['emotional_score'].values,
                method_name,
                'Creativity_vs_Emotional'
            )
            results.append(creative_emotional_result)
        else:
            # 文件加载失败时添加占位结果
            results.append({
                'Method': method_name,
                'Score_Pair': 'Overall_vs_Color',
                'Correlation_Coefficient_r': 'File_Error',
                'P_Value': 'File_Error',
                'Valid_Pairs': 0,
                'Note': 'File loading failed or missing columns'
            })
            results.append({
                'Method': method_name,
                'Score_Pair': 'Creativity_vs_Emotional',
                'Correlation_Coefficient_r': 'File_Error',
                'P_Value': 'File_Error',
                'Valid_Pairs': 0,
                'Note': 'File loading failed or missing columns'
            })
    
    # 创建结果DataFrame并保存到CSV
    results_df = pd.DataFrame(results)
    output_file = 'two_correlations_results.csv'
    
    try:
        results_df.to_csv(output_file, index=False)
        print(f"\n结果已成功保存到 {output_file}")
        print("\n结果概览:")
        print(results_df.to_string(index=False))
    except Exception as e:
        print(f"保存结果到 {output_file} 时出错: {e}")

if __name__ == "__main__":
    main()