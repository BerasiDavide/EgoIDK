'''Qwen2.5-VL on vLLM, with frames prepared by qwen_vl_utils.

Known limitation (vLLM 0.19.1): vLLM drops the video metadata for Qwen2.5-VL, so the time positions
(second_per_grid_ts) assume 24 fps instead of the sampling rate. Frame order is preserved.'''

import os

os.environ["VIDEO_READER_BACKEND"] = "decord"

import torch  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from models.vllm_common import finish_usage  # noqa: E402


class Qwen25VL:
    RUN_PARAMS = {
        "fps": "fps",
        "num_frames": "nf",
        "max_pixels": "px",
        "temperature": "t",
    }
    EXCLUSIVE_PARAMS = (("fps", "num_frames"),)
    # Pixel budgets rendered as visual tokens (one token per 28x28 px).
    PARAM_FORMATTERS = {
        "max_pixels": lambda v: f"{v // (28 * 28)}" if v % (28 * 28) == 0 else str(v),
        "min_pixels": lambda v: f"{v // (28 * 28)}" if v % (28 * 28) == 0 else str(v),
    }

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        temperature: float = 0.0,
        seed: int = 42,
        max_output_tokens: int = 1024,
        fps: float | None = 2.0,
        num_frames: int | None = None,
        min_pixels: int = 16 * 28 * 28,
        max_pixels: int = 768 * 28 * 28,
        tensor_parallel_size: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
    ):
        '''min/max_pixels bound each frame's pixels.'''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        self.fps = fps
        self.num_frames = num_frames
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=tensor_parallel_size, limit_mm_per_prompt={"video": 1})
        self.processor = AutoProcessor.from_pretrained(model)
        ip = self.processor.image_processor
        self._merged_patch = getattr(ip, "patch_size", 14) * getattr(ip, "merge_size", 2)

    def _frame_kwargs(self) -> dict:
        if self.fps is not None:
            return {"fps": self.fps}
        if self.num_frames is not None:
            return {"nframes": self.num_frames}
        return {}

    def _build_messages(self, video_path: str, prompt: str) -> list[dict]:
        # Video before text, as in the model card.
        return [{"role": "user", "content": [
            {"type": "video", "video": video_path, "min_pixels": self.min_pixels,
             "max_pixels": self.max_pixels, **self._frame_kwargs()},
            {"type": "text", "text": prompt},
        ]}]

    def _prepare_llm_input(self, messages: list[dict]) -> tuple[dict, dict]:
        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
        '''(video_path, prompt) pairs -> (raw outputs, per-sample infos), in chunks of batch_size clips.'''
        outputs, infos = [], []
        for start in range(0, len(samples), batch_size):
            batch = [self._prepare_llm_input(self._build_messages(vp, q))
                     for vp, q in tqdm(samples[start:start + batch_size], desc="Preparing videos")]
            outputs.extend(self.llm.generate([inp for inp, _ in batch], sampling_params=self.sampling_params))
            infos.extend(info for _, info in batch)
        for out, info in zip(outputs, infos):
            info["usage"] = finish_usage(out)
        return [out.outputs[0].text for out in outputs], infos
