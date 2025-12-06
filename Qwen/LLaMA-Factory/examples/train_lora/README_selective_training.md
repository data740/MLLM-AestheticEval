# Qwen2.5VL 选择性微调指南

## 概述

本指南介绍如何使用修改后的LLaMA Factory对Qwen2.5VL多模态大模型进行选择性微调，支持三选一微调：
1. 只微调LLM部分
2. 只微调Vision部分  
3. 只微调Adapter部分

## 新增参数说明

在`FinetuningArguments`中新增了两个控制参数：

- `enable_vision_lora: bool` - 是否启用Vision Tower的LoRA微调
- `enable_adapter_lora: bool` - 是否启用Multi-modal Projector的LoRA微调

## 使用方法

### 1. 只微调LLM部分（默认行为）
```yaml
freeze_vision_tower: true
freeze_multi_modal_projector: true
enable_vision_lora: false
enable_adapter_lora: false
```

### 2. 只微调Vision部分
```yaml
freeze_vision_tower: false
freeze_multi_modal_projector: true
enable_vision_lora: true
enable_adapter_lora: false
```

### 3. 只微调Adapter部分
```yaml
freeze_vision_tower: true
freeze_multi_modal_projector: false
enable_vision_lora: false
enable_adapter_lora: true
```

## 技术实现

### 修改的文件

1. **src/llamafactory/hparams/finetuning_args.py**
   - 添加了`enable_vision_lora`和`enable_adapter_lora`参数

2. **src/llamafactory/model/model_utils/misc.py**
   - 修改了`find_all_linear_modules`函数，支持选择性包含vision和adapter模块

3. **src/llamafactory/model/model_utils/visual.py**
   - 修改了`get_forbidden_modules`函数，根据新的参数决定哪些模块被禁止

4. **src/llamafactory/model/adapter.py**
   - 更新了LoRA微调的调用逻辑，传递新的参数

### 核心逻辑

- 当`enable_vision_lora=True`时，即使`freeze_vision_tower=True`，vision部分仍会被包含在LoRA微调中
- 当`enable_adapter_lora=True`时，即使`freeze_multi_modal_projector=True`，adapter部分仍会被包含在LoRA微调中
- 这允许用户通过简单的true/false设置来选择微调哪个部分

## 注意事项

1. 这些新参数只影响LoRA微调（`finetuning_type: lora`）
2. 对于Full微调（`finetuning_type: full`），仍然使用原有的`freeze_*`参数
3. 建议根据具体任务需求选择合适的微调策略：
   - 如果主要任务是图像理解，可以尝试微调vision部分
   - 如果主要任务是多模态对齐，可以尝试微调adapter部分
   - 如果主要任务是文本生成，可以只微调LLM部分

## 示例配置文件

参考`qwen2_5vl_selective_training.yaml`文件，其中包含了三种微调模式的配置示例。
