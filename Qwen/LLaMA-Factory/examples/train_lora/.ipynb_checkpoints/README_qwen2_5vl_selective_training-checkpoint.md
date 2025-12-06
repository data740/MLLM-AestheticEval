# Qwen2.5VL 选择性微调指南

## 概述

这个功能允许您对Qwen2.5VL多模态大模型的不同部分进行选择性微调，而不是默认只微调LLM部分。

## 功能特点

- **选择性冻结**：可以选择冻结vision tower、multi-modal projector或language model中的任意部分
- **灵活配置**：通过简单的true/false参数控制微调范围
- **WebUI支持**：在训练界面中提供直观的复选框选项
- **配置文件支持**：支持通过YAML配置文件进行设置

## 使用方法

### 1. WebUI界面使用

在训练界面中，展开"多模态配置"选项卡，您会看到三个选项：

- **冻结视觉塔 (Freeze Vision Tower)**：勾选后冻结vision相关模块
- **冻结多模态投影器 (Freeze Multi-Modal Projector)**：勾选后冻结adaptor相关模块（默认勾选）
- **冻结语言模型 (Freeze Language Model)**：勾选后冻结LLM相关模块

### 2. 配置文件使用

在YAML配置文件中添加以下参数：

```yaml
# 选择性冻结配置
freeze_vision_tower: true/false    # 是否冻结视觉塔
freeze_multi_modal_projector: true/false  # 是否冻结多模态投影器
freeze_language_model: true/false  # 是否冻结语言模型
```

## 微调模式示例

### 模式1：只微调LLM部分（默认）
```yaml
freeze_vision_tower: true
freeze_multi_modal_projector: true
freeze_language_model: false
```

### 模式2：只微调Vision部分
```yaml
freeze_vision_tower: false
freeze_multi_modal_projector: true
freeze_language_model: true
```

### 模式3：只微调Adaptor部分
```yaml
freeze_vision_tower: true
freeze_multi_modal_projector: false
freeze_language_model: true
```

### 模式4：同时微调Vision和Adaptor
```yaml
freeze_vision_tower: false
freeze_multi_modal_projector: false
freeze_language_model: true
```

### 模式5：同时微调LLM和Adaptor
```yaml
freeze_vision_tower: true
freeze_multi_modal_projector: false
freeze_language_model: false
```

## 技术实现

该功能基于LlamaFactory现有的冻结机制实现：

1. **参数定义**：在`FinetuningArguments`中定义了三个冻结参数
2. **UI集成**：在WebUI训练界面添加了对应的复选框控件
3. **逻辑处理**：在`get_forbidden_modules`函数中根据这些参数决定哪些模块被冻结
4. **参数传递**：通过runner将UI参数传递到训练配置中

## 注意事项

1. **默认行为**：如果不设置这些参数，默认行为是冻结vision tower和multi-modal projector，只微调language model
2. **内存使用**：微调更多部分会增加显存使用量
3. **训练效果**：不同的微调策略可能产生不同的训练效果，建议根据具体任务选择合适的模式
4. **兼容性**：该功能与所有微调方法（LoRA、Freeze、Full）兼容

## 示例命令

```bash
# 使用配置文件进行选择性微调
llamafactory-cli train examples/train_lora/qwen2_5vl_selective_training.yaml

# 或者通过命令行参数
llamafactory-cli train \
    --model_name_or_path Qwen/Qwen2.5-VL-7B-Instruct \
    --template qwen2_vl \
    --finetuning_type lora \
    --dataset alpaca_gpt4_en \
    --freeze_vision_tower true \
    --freeze_multi_modal_projector false \
    --freeze_language_model true \
    --output_dir saves/qwen2_5vl_adaptor_only
```
