import json
import csv
import os
from tqdm import tqdm

def extract_scores_from_json(json_file_path, csv_file_path):
    """
    从JSON文件提取评分数据并保存到CSV文件
    
    参数:
    json_file_path: JSON文件路径
    csv_file_path: CSV输出文件路径
    """
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 创建CSV文件并写入表头
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            'image', 
            'overall_score', 
            'overall_beauty', 
            'composition',
            'color', 
            'creativity', 
            'emotional_expression'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # 处理每个数据项并显示进度条
        for item in tqdm(data, desc="处理JSON数据"):
            # 提取图片名称
            if 'images' in item and len(item['images']) > 0:
                image_path = item['images'][0]
                image_name = os.path.basename(image_path)
            else:
                image_name = "未知"
            
            # 提取评分
            scores = {}
            if 'messages' in item:
                messages = item['messages']
                # 按照固定顺序提取评分
                score_keys = [
                    'overall_score',
                    'overall_beauty',
                    'composition',
                    'color',
                    'creativity',
                    'emotional_expression'
                ]
                
                for i in range(6):
                    score_index = i * 2 + 1  # 评分在消息中的位置
                    if score_index < len(messages) and 'content' in messages[score_index]:
                        try:
                            scores[score_keys[i]] = float(messages[score_index]['content'])
                        except ValueError:
                            scores[score_keys[i]] = None
                    else:
                        scores[score_keys[i]] = None
            
            # 写入CSV行
            writer.writerow({
                'image': image_name,
                'overall_score': scores.get('overall_score'),
                'overall_beauty': scores.get('overall_beauty'),
                'composition': scores.get('composition'),
                'color': scores.get('color'),
                'creativity': scores.get('creativity'),
                'emotional_expression': scores.get('emotional_expression')
            })

if __name__ == "__main__":
    # 设置文件路径
    json_file = "test.json"
    csv_file = "ans.csv"
    
    # 执行提取过程
    extract_scores_from_json(json_file, csv_file)
    
    print(f"\n处理完成！结果已保存到 {csv_file}")