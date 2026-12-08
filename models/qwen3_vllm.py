'''Qwen3-VL-Instruct on vLLM, with frames prepared by qwen_vl_utils.'''

import os

os.environ["VIDEO_READER_BACKEND"] = "decord"

import torch  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from models.vllm_common import finish_usage, split_think_tags  # noqa: E402


class Qwen3VL:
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
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        temperature: float = 0,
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
        min_pixels: int = 16 * 32 * 32,
        max_pixels: int = 768 * 32 * 32,
        tensor_parallel_size: int = torch.cuda.device_count(),
    ):
        '''Sampling knobs left None keep vLLM's default. min/max_pixels bound each frame's pixels.'''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        sampling_kwargs = dict(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        for name, value in (("top_p", top_p), ("top_k", top_k), ("min_p", min_p),
                            ("presence_penalty", presence_penalty), ("repetition_penalty", repetition_penalty)):
            if value is not None:
                sampling_kwargs[name] = value
        self.sampling_params = SamplingParams(**sampling_kwargs)
        self.enable_thinking = enable_thinking
        self.fps = fps
        self.num_frames = num_frames
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        self.llm = LLM(model=model, max_model_len=32768, gpu_memory_utilization=0.85,
                       tensor_parallel_size=tensor_parallel_size, limit_mm_per_prompt={"video": 1})
        self.processor = AutoProcessor.from_pretrained(model)
        ip = self.processor.image_processor
        self._merged_patch = getattr(ip, "patch_size", 16) * getattr(ip, "merge_size", 2)

    def split_thinking(self, text: str):
        return split_think_tags(text, thinking_requested=self.enable_thinking)

    def _frame_kwargs(self) -> dict:
        if self.fps is not None:
            return {"fps": self.fps, "do_sample_frames": True}
        if self.num_frames is not None:
            return {"nframes": self.num_frames, "do_sample_frames": False}
        return {"do_sample_frames": True}

    def _build_messages(self, video_path: str, prompt: str) -> list[dict]:
        # Video before text, as in the model card.
        return [{"role": "user", "content": [
            {"type": "video", "video": video_path, "min_pixels": self.min_pixels,
             "max_pixels": self.max_pixels, **self._frame_kwargs()},
            {"type": "text", "text": prompt},
        ]}]

    def _prepare_llm_input(self, messages: list[dict]) -> tuple[dict, dict]:
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True)
        info = {}
        if video_inputs is not None:
            num_frames, _, H, W = video_inputs[0][0].shape  # video_inputs[0] = (frames, metadata)
            info = {"num_frames": num_frames, "frames_indices": video_inputs[0][1]["frames_indices"],
                    "W": W, "H": H, "merged_patch": self._merged_patch}
        mm_data = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs
        return {"prompt": prompt_text, "multi_modal_data": mm_data, "mm_processor_kwargs": video_kwargs}, info

    def batch_inference(self, samples: list[tuple[str, str]], batch_size: int = 64) -> tuple[list[str], list[dict]]:
        '''(video_path, prompt) pairs -> (raw outputs, per-sample infos).'''
        outputs, infos = [], []
        for start in range(0, len(samples), batch_size):
            batch = [self._prepare_llm_input(self._build_messages(vp, q))
                     for vp, q in tqdm(samples[start:start + batch_size], desc="Preparing videos")]
            outputs.extend(self.llm.generate([inp for inp, _ in batch], sampling_params=self.sampling_params))
            infos.extend(info for _, info in batch)
        for out, info in zip(outputs, infos):
            info["usage"] = finish_usage(out)
        return [out.outputs[0].text for out in outputs], infos
