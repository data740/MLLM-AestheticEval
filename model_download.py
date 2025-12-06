from modelscope import snapshot_download

model_dir = snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", cache_dir='/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct')

model_dir = snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", cache_dir='/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct')

model_dir = snapshot_download('llava-hf/llava-1.5-7b-hf', cache_dir='/root/autodl-tmp/llava1.5-7b')

model_dir = snapshot_download('LLM-Research/gemma-3-4b-it',cache_dir='/root/autodl-tmp/Gemma-3-4B-Instruct')
