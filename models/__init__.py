'''
Model registry: --model name -> checkpoint and adapter class.

Open models are loaded from their Hugging Face hub id, or from checkpoints/<repo name> when that
folder exists. API models are matched by name prefix (gemini-*, gpt-*).
'''

import importlib
import os

# name: (Hugging Face hub id, module, class)
OPEN_MODELS = {
    "qwen25vl_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "models.qwen2_vllm", "Qwen25VL"),
    "qwen3vl_8b": ("Qwen/Qwen3-VL-8B-Instruct", "models.qwen3_vllm", "Qwen3VL"),
    "qwen35_4b": ("Qwen/Qwen3.5-4B", "models.qwen35_vllm", "Qwen35VL"),
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "models.qwen35_vllm", "Qwen35VL"),
    "qwen35_27b": ("Qwen/Qwen3.5-27B", "models.qwen35_vllm", "Qwen35VL"),
    "qwen35_35b_a3": ("Qwen/Qwen3.5-35B-A3B", "models.qwen35_vllm", "Qwen35VL"),
    "internvl35_4b": ("OpenGVLab/InternVL3_5-4B", "models.internvl_vllm", "InternVL"),
    "internvl35_8b": ("OpenGVLab/InternVL3_5-8B", "models.internvl_vllm", "InternVL"),
    "internvl35_38b": ("OpenGVLab/InternVL3_5-38B", "models.internvl_vllm", "InternVL"),
    "internvl35_30b_a3b": ("OpenGVLab/InternVL3_5-30B-A3B", "models.internvl_vllm", "InternVL"),
    "internvideo3_8b": ("yanziang/InternVideo3-8B-Instruct", "models.internvideo3", "InternVideo3"),
    "molmo2_8b": ("allenai/Molmo2-8B", "models.molmo2_vllm", "Molmo2"),
    "gemma4_31b": ("google/gemma-4-31B-it", "models.gemma4_vllm", "Gemma4"),
}

# name prefix: (module, video class, text-only class)
API_MODELS = {
    "gemini": ("models.gemini", "Gemini", "GeminiLLM"),
    "gpt": ("models.gpt", "GPT", None),
}


def _api_entry(name: str):
    return next((entry for prefix, entry in API_MODELS.items() if name.startswith(prefix)), None)


def get_video_model_class(name: str):
    if name in OPEN_MODELS:
        _, module, cls = OPEN_MODELS[name]
        return getattr(importlib.import_module(module), cls)
    entry = _api_entry(name)
    return getattr(importlib.import_module(entry[0]), entry[1]) if entry else None


# Open models with a text-only class: the open judge.
OPEN_TEXT_MODELS = {"qwen35_35b_a3"}


def get_text_model_class(name: str):
    '''Text-only models: the judges (Gemini, Qwen3.5-35B-A3B) and the blind baseline (Gemini).'''
    if name in OPEN_TEXT_MODELS:
        return importlib.import_module("models.vllm_text").VLLMText
    entry = _api_entry(name)
    return getattr(importlib.import_module(entry[0]), entry[2]) if entry and entry[2] else None


def resolve_checkpoint(name: str) -> str:
    '''The `model` argument of the adapter: a local checkpoint, a hub id, or the API model name.'''
    if name in OPEN_MODELS:
        hub_id = OPEN_MODELS[name][0]
        local = os.path.join("checkpoints", hub_id.split("/")[-1])
        return local if os.path.isdir(local) else hub_id
    if _api_entry(name):
        return name
    raise ValueError(f"Unknown model {name}. Available: {available_models()}")


def available_models() -> list[str]:
    return sorted(OPEN_MODELS) + ["gemini-*", "gpt-*"]
