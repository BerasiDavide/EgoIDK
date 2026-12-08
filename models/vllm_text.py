'''Text-only LLM on vLLM: the open judge (Qwen3.5-35B-A3B).'''

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


class VLLMText:
    RUN_PARAMS = {"enable_thinking": "think", "temperature": "t"}

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_output_tokens: int = 1024,
        enable_thinking: bool = False,
        tensor_parallel_size: int = torch.cuda.device_count(),
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.80,
    ):
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        self.enable_thinking = enable_thinking
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=tensor_parallel_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model)

    def batch_inference(self, prompts: list[str], batch_size: int = 64) -> list[str]:
        outputs = []
        for start in range(0, len(prompts), batch_size):
            texts = self.tokenizer.apply_chat_template(
                [[{"role": "user", "content": p}] for p in prompts[start:start + batch_size]],
                tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
            outputs.extend(self.llm.generate(texts, self.sampling_params))
        return [out.outputs[0].text for out in outputs]
