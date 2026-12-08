'''Qwen3.5 (natively multimodal) on vLLM. vLLM samples the frames (media_io_kwargs) and resizes them
(mm_processor_kwargs), so no qwen_vl_utils preprocessing is needed.'''

import os

import torch
from transformers import AutoConfig, AutoProcessor
from vllm import LLM, SamplingParams

from models.vllm_common import finish_usage, split_think_tags

os.environ["VIDEO_READER_BACKEND"] = "decord"


class Qwen35VL:
    RUN_PARAMS = {
        "fps": "fps",
        "num_frames": "nf",
        "enable_thinking": "think",
        "max_pixels": "px",
        "temperature": "t",
        "top_p": "topp",
        "top_k": "topk",
        "min_p": "minp",
        "presence_penalty": "pp",
        "repetition_penalty": "rp",
    }
    EXCLUSIVE_PARAMS = (("fps", "num_frames"),)
    # Pixel budgets rendered as visual tokens (one token per 32x32 px).
    PARAM_FORMATTERS = {
        "max_pixels": lambda v: f"{v // (32 * 32)}" if v % (32 * 32) == 0 else str(v),
        "min_pixels": lambda v: f"{v // (32 * 32)}" if v % (32 * 32) == 0 else str(v),
    }

    def __init__(
        self,
        model: str = "Qwen/Qwen3.5-9B",
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        seed: int = 42,
        max_output_tokens: int = 1024,
        fps: float | None = 2.0,
        num_frames: int | None = None,
        enable_thinking: bool = False,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        tensor_parallel_size: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
        max_num_batched_tokens: int | None = None,
        allowed_local_media_path: str = "/",
    ):
        '''
        top_p, top_k, min_p, presence_penalty, repetition_penalty: None keeps vLLM's default.
        min_pixels / max_pixels: bounds on the pixel budget of the WHOLE video (all sampled frames),
            so more frames means smaller frames. None keeps the checkpoint's default.
        max_num_batched_tokens: also sizes the encoder cache; raise it if one clip's visual tokens
            exceed it (high fps x resolution).
        '''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        self.enable_thinking = enable_thinking
        self.fps = fps
        self.num_frames = num_frames
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self._default_size = (self._read_default_size(model)
                              if (min_pixels is not None or max_pixels is not None) else None)

        # vLLM does not report the sampled frames; they are counted in the expanded prompt.
        config = AutoConfig.from_pretrained(model)
        self._vision_start_id = config.vision_start_token_id
        self._temporal_patch = getattr(config.vision_config, "temporal_patch_size", 2)
        self._video_token_id = getattr(config, "video_token_id", None)

        sampling_kwargs = dict(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        for name, value in (("top_p", top_p), ("top_k", top_k), ("min_p", min_p),
                            ("presence_penalty", presence_penalty), ("repetition_penalty", repetition_penalty)):
            if value is not None:
                sampling_kwargs[name] = value
        self.sampling_params = SamplingParams(**sampling_kwargs)

        self.llm = LLM(
            model=model,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            limit_mm_per_prompt={"video": 1},
            allowed_local_media_path=allowed_local_media_path,
            media_io_kwargs=self._media_io_kwargs(),
        )

    def split_thinking(self, text: str):
        return split_think_tags(text, thinking_requested=self.enable_thinking)

    def _media_io_kwargs(self) -> dict:
        if self.num_frames is not None:
            return {"video": {"num_frames": self.num_frames}}
        if self.fps is not None:
            # num_frames=-1 lifts vLLM's default 32-frame cap.
            return {"video": {"fps": self.fps, "num_frames": -1}}
        return {}

    def _mm_processor_kwargs(self) -> dict | None:
        if self.min_pixels is None and self.max_pixels is None:
            return None
        size = dict(self._default_size)
        if self.min_pixels is not None:
            size["shortest_edge"] = self.min_pixels
        if self.max_pixels is not None:
            size["longest_edge"] = self.max_pixels
        return {"size": size}

    @staticmethod
    def _read_default_size(model: str) -> dict:
        size = AutoProcessor.from_pretrained(model).video_processor.size
        return {"shortest_edge": size["shortest_edge"], "longest_edge": size["longest_edge"]}

    @staticmethod
    def _build_conversation(video_path: str, prompt: str) -> list[dict]:
        return [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "video_url", "video_url": {"url": f"file://{os.path.realpath(video_path)}"}},
        ]}]

    def _video_info(self, output, video_path: str) -> dict:
        '''Frames and tokens per frame, counted in the expanded prompt: one vision_start token per
        temporal step (= temporal_patch_size frames), one video token per visual token.'''
        ids = output.prompt_token_ids or []
        t = ids.count(self._vision_start_id)
        info = {"video_path": video_path, "num_frames": t * self._temporal_patch if t else None}
        if t and self._video_token_id is not None:
            info["tokens_per_frame"] = ids.count(self._video_token_id) // t
        return info

    def _chat_template_kwargs(self) -> dict:
        # Passed explicitly: the template's default is thinking on.
        kwargs = {"enable_thinking": self.enable_thinking}
        if self.enable_thinking:
            kwargs["reasoning_effort"] = "auto"
        return kwargs

    def batch_inference(self, samples: list[tuple[str, str]], batch_size: int = 8) -> tuple[list[str], list[dict]]:
        '''(video_path, prompt) pairs -> (raw outputs, per-sample infos). Clips are fed in chunks of
        batch_size to bound the memory of decoded frames.'''
        conversations = [self._build_conversation(vp, q) for vp, q in samples]
        results, infos = [], []
        for start in range(0, len(conversations), batch_size):
            outputs = self.llm.chat(
                conversations[start:start + batch_size],
                sampling_params=self.sampling_params,
                mm_processor_kwargs=self._mm_processor_kwargs(),
                chat_template_kwargs=self._chat_template_kwargs(),
            )
            for out, (vp, _) in zip(outputs, samples[start:start + batch_size]):
                results.append(out.outputs[0].text)
                infos.append({**self._video_info(out, vp), "usage": finish_usage(out)})
        return results, infos
