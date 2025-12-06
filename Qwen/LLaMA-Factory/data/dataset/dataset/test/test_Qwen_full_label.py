import pandas as pd
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
from tqdm import tqdm
import re
import gc

# 1. 定义模型路径
model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-7B/adapter+VIT/full_label_one/predict_model"
#model_path = "/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Medicine/LLaMA-Factory/saves/Qwen2.5VL-7B/full_label_one/predict_model"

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

# prompt = """
# Please act as a professional photography critic and evaluate the following image.

# **Part 1: Detailed Analysis**  
# Rate the image on a scale of 1-9 (9 being the highest) for each of the following aspects. Internally generate a brief justification for each score but do not output it.

# - **Overall Aesthetic**: What is the overall harmony of the picture like? How is the appeal of the image? How is the clarity of the visual theme presented?
# - **Composition**: How are the elements arranged? How do the lines and framing guide the viewer's gaze? Is the composition dynamic or static?
# - **Color**: How do the colors complement or clash with each other? What is the tone and saturation like? How do the colors render the emotion?
# - **Creativity**: How unique is the image? How imaginative is it? What is the visual impact?
# - **Emotional Expression**: What emotion does the image convey? Is there a story or atmosphere? How is the mood expressed?

# **Part 2: Overall Score & Summary**  
# Rate the image on a scale of 1-9 (9 being the highest) for each of the following aspects. Internally generate a brief justification for each score but do not output it.
# - **Overall Score**: Based on your analysis, provide a final score from 1-9.    

# Score the following image on a scale of 1-9.  
# Your response must strictly follow the format below: Output only a single line of 6 numbers, separated by commas. Do not include any text, titles, spaces, or line breaks before or after the numbers.  
# The numbers must be in this order: Overall Aesthetic, Composition, Color, Creativity, Emotional Expression, Overall Score. 
# Expected output example: 5.322,6.478,4.566,5.3456,6.423,5.675

# """

prompt = """
Please act as a professional photography critic and evaluate the following image. 
Rate the image on a scale of 1-9 (9 being the highest) for each of the following aspects. Internally generate a brief justification for each score but do not output it.

- **Overall Aesthetic**: What is the overall harmony of the picture like? How is the appeal of the image? How is the clarity of the visual theme presented?
- **Composition**: How are the elements arranged? How do the lines and framing guide the viewer's gaze? Is the composition dynamic or static?
- **Color**: How do the colors complement or clash with each other? What is the tone and saturation like? How do the colors render the emotion?
- **Creativity**: How unique is the image? How imaginative is it? What is the visual impact?
- **Emotional Expression**: What emotion does the image convey? Is there a story or atmosphere? How is the mood expressed?  

Score the following image on a scale of 1-9.  
Your response must strictly follow the format below: Output only a single line of 6 numbers, separated by commas. Do not include any text, titles, spaces, or line breaks before or after the numbers.  
The numbers must be in this order: Overall Aesthetic, Composition, Color, Creativity, Emotional Expression, Overall Score. 
Expected output example: 5.322,6.478,4.566,5.3456,6.423,5.675
"""

# 5. 准备输出文件
output_file = 'analyse/Qwen2.5VL-7B/VIT+adaptor/full_label_one/predict.csv'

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
        continue
    
    image_path = os.path.join('images', image_name)
    if not os.path.exists(image_path):
        print(f"警告: 图片 {image_path} 不存在，跳过。")
        continue
    
    image = Image.open(image_path).convert('RGB')
    image = resize_image(image, max_size=512)
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device, dtype=torch.bfloat16)
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=100)
        generated_text = processor.batch_decode(generated_ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        
    # print(f"生成的文本: {generated_text}")
    # 修改点：从响应中提取所有6个分数
    try:
        # 匹配所有数字（包括小数）
        numbers = re.findall(r'\d+\.\d+|\d+', generated_text)
        if len(numbers) == 6:
            # 转换为浮点数，确保在1-9范围内，保留4位小数
            scores = [max(1.0, min(9.0, round(float(num), 4))) for num in numbers[:6]]
        else:
            print(f"警告: 图片 {image_name} 的输出中只找到 {len(numbers)} 个数字，需要6个。使用None填充。")
            scores = [None] * 6
    except Exception as e:
        print(f"错误: 解析分数失败 '{generated_text}' 对于图片 {image_name}，错误: {e}，使用None填充。")
        scores = [None] * 6
    
    # 保存结果（注意分数顺序与提示中一致）
    result_row = {
        'image': image_name,
        'overall_score': scores[5],  # 第6个是Overall Score
        'aesthetic_score': scores[0],  # 第1个是Overall Aesthetic
        'composition_score': scores[1],  # 第2个是Composition
        'color_score': scores[2],  # 第3个是Color
        'creativity_score': scores[3],  # 第4个是Creativity
        'emotional_score': scores[4]   # 第5个是Emotional Expression
    }
    
    # 追加到CSV文件
    result_df = pd.DataFrame([result_row])
    result_df.to_csv(output_file, mode='a', header=False, index=False)
    
    # 释放内存
    del inputs, generated_ids, image
    gc.collect()
    torch.cuda.empty_cache()

print(f"所有评分完成！结果已保存到 {output_file}")

