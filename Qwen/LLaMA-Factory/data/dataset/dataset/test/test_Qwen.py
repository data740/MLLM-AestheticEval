import pandas as pd
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
from tqdm import tqdm
import re
import gc

# 1. 定义模型路径
# model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-7B/overall_score/predict_model"
#model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-7B/full_label/predict_model"
#model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-3B/overall_score/predict_model"
#model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-3B/full_label/predict_model"
model_path= "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-7B/adapter+VIT/overall_score/predict_model"
# 2. 加载模型和处理器
print("Loading model and processor...")
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# 使用bfloat16精度加载模型，比float16更稳定，比float32节省显存
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,  # 使用bfloat16精度
    device_map="auto"
)

# 将模型设置为评估模式并禁用梯度计算
model.eval()
print("Model loaded.")

# 3. 读取测试集
ans_df = pd.read_csv('ans/ans.csv')
image_names = ans_df['image'].tolist()

# 4. 定义六个评分问题
questions = [
    "Please rate the overall image (1-9 points)",
    "Please rate the overall aesthetics of the image (1-9 points)",
    "Please rate the composition of the image (1-9 points)",
    "Please rate the colors of the image (1-9 points)",
    "Please rate the creativity of the image (1-9 points)",
    "Please rate the emotional expression of the image (1-9 points)"
]

# 5. 准备输出文件
output_file = 'analyse/Qwen2.5VL-7B/VIT+adaptor/overall_score/predict.csv'

# 检查文件是否存在，如果存在则先修复可能存在的重复表头问题
if os.path.exists(output_file):
    try:
        existing_df = pd.read_csv(output_file)
        existing_df = existing_df[existing_df['image'] != 'image']  # 去除重复表头
        existing_df.to_csv(output_file, index=False)
        print(f"已修复现有文件中的重复表头问题")
    except Exception as e:
        print(f"修复文件时出错: {e}, 重新创建文件")
        pd.DataFrame(columns=[
            'image', 'overall_score', 'aesthetic_score', 'composition_score',
            'color_score', 'creativity_score', 'emotional_score'
        ]).to_csv(output_file, index=False)
else:
    pd.DataFrame(columns=[
        'image', 'overall_score', 'aesthetic_score', 'composition_score',
        'color_score', 'creativity_score', 'emotional_score'
    ]).to_csv(output_file, index=False)

# 6. 获取已处理的图片列表，避免重复处理
processed_images = set()
if os.path.exists(output_file):
    try:
        processed_df = pd.read_csv(output_file)
        processed_images = set(processed_df['image'].tolist())
    except:
        processed_images = set()

# 7. 图像尺寸调整函数
def resize_image(image, max_size=512):
    """调整图像大小，减少显存占用"""
    width, height = image.size
    if max(width, height) > max_size:
        scale = max_size / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image

# 8. 处理每张图片
for image_name in tqdm(image_names, desc="评分进度"):
    if image_name in processed_images:
        continue  # 跳过已处理的图片
    
    image_path = os.path.join('images', image_name)
    
    if not os.path.exists(image_path):
        print(f"警告: 图片 {image_path} 不存在，跳过。")
        continue
    
    # 加载并调整图像大小
    image = Image.open(image_path).convert('RGB')
    image = resize_image(image, max_size=512)  # 调整图像大小
    
    scores = []
    
    # 对每个问题进行提问
    for question in questions:
        # 构建模型期望的消息格式
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        # 使用处理器准备输入
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
        
        # 将输入移动到模型所在的设备，并使用半精度
        inputs = inputs.to(model.device, dtype=torch.bfloat16)
        
        # 禁用梯度计算，减少显存占用
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=15)
            generated_text = processor.batch_decode(generated_ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        
        # 从响应中提取分数（支持小数）
        try:
            # 匹配数字，包括小数
            match = re.search(r'(\d+\.\d+|\d+)', generated_text)
            if match:
                score = float(match.group(1))
                score = round(score, 4)  # 保留4位小数
                score = max(1.0, min(9.0, score))  # 确保分数在1-9之间
            else:
                score = None
        except Exception as e:
            print(f"错误: 无法解析分数 '{generated_text}' 对于图片 {image_name}, 问题 '{question}'，错误: {e}，使用None代替。")
            score = None
        
        scores.append(score)
        
        # 关键优化：释放不再需要的变量和清理缓存
        del inputs, generated_ids
        gc.collect()
        torch.cuda.empty_cache()
    
    # 实时保存单张图片的结果
    result_row = {
        'image': image_name,
        'overall_score': scores[0],
        'aesthetic_score': scores[1],
        'composition_score': scores[2],
        'color_score': scores[3],
        'creativity_score': scores[4],
        'emotional_score': scores[5]
    }
    
    # 追加到CSV文件
    result_df = pd.DataFrame([result_row])
    result_df.to_csv(output_file, mode='a', header=False, index=False)
    
    # 释放图像相关内存
    del image
    gc.collect()
    torch.cuda.empty_cache()

print(f"所有评分完成！结果已保存到 {output_file}")