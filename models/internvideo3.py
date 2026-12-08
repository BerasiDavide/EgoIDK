'''InternVideo3-Instruct through transformers (its architecture is not in vLLM). Needs
transformers==4.57.3: the shipped remote code predates transformers 5.

Video is processed as in Qwen3-VL: frames sampled by fps or num_frames, and min/max_pixels bound the
pixel budget of the whole video. The chat template has no thinking switch, so enable_thinking has no
effect (it only appears in the output filename).'''

import os

os.environ.setdefault("VIDEO_READER_BACKEND", "decord")

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoModelForCausalLM, AutoProcessor, set_seed  # noqa: E402

from models.vllm_common import split_think_tags  # noqa: E402


class InternVideo3:
    RUN_PARAMS = {
        "fps": "fps",
        "num_frames": "nf",
        "enable_thinking": "think",
        "max_pixels": "px",
        "min_pixels": "minpx",
        "temperature": "t",
        "top_p": "topp",
        "top_k": "topk",
    }
    EXCLUSIVE_PARAMS = (("fps", "num_frames"),)
    # Pixel budgets rendered as visual tokens (one token per 32x32 px).
    PARAM_FORMATTERS = {
        "max_pixels": lambda v: f"{v // (32 * 32)}" if v % (32 * 32) == 0 else str(v),
        "min_pixels": lambda v: f"{v // (32 * 32)}" if v % (32 * 32) == 0 else str(v),
    }

    def __init__(
        self,
        model: str = "yanziang/InternVideo3-8B-Instruct",
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int = 42,
        max_output_tokens: int = 1024,
        fps: float | None = 2.0,
        num_frames: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        enable_thinking: bool = False,
        attn_implementation: str = "sdpa",
        device_map: str = "auto",
    ):
        '''temperature 0 is greedy; top_p/top_k apply only when sampling. Set min_pixels and max_pixels
        together, or neither to keep the checkpoint's budget.'''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        if fps is None and num_frames is None:
            raise ValueError("Specify one of fps or num_frames.")
        if (min_pixels is None) != (max_pixels is None):
            raise ValueError("Set both min_pixels and max_pixels, or neither.")
        self.fps = fps
        self.num_frames = num_frames
        self.seed = seed
        self.max_output_tokens = max_output_tokens
        self.do_sample = temperature > 0
        self.gen_kwargs = {}
        if self.do_sample:
            self.gen_kwargs["temperature"] = temperature
            if top_p is not None:
                self.gen_kwargs["top_p"] = top_p
            if top_k is not None:
                self.gen_kwargs["top_k"] = top_k

        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, attn_implementation=attn_implementation,
            device_map=device_map, trust_remote_code=True).eval()
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        if min_pixels is not None:
            self.processor.video_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        vp = self.processor.video_processor
        self._patch_size = getattr(vp, "patch_size", 16)
        self._temporal_patch_size = getattr(vp, "temporal_patch_size", 2)
        self._merged_patch = self._patch_size * getattr(vp, "merge_size", 2)

    @staticmethod
    def split_thinking(text: str):
        return split_think_tags(text, thinking_requested=False)

    def _prepare_inputs(self, video_path: str, prompt: str):
        video = {"type": "video", "video": os.path.realpath(video_path)}
        if self.fps is not None:
            video["fps"] = self.fps
        else:
            video["num_frames"] = self.num_frames
        messages = [{"role": "user", "content": [video, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            **({"fps": self.fps} if self.fps is not None else {}),
        ).to(self.model.device)
        info = {"video_path": video_path}
        grid = inputs.get("video_grid_thw")  # [t, h, w] in patches, t already temporally merged
        if grid is not None:
            grid_t, grid_h, grid_w = (int(x) for x in grid[0].tolist())
            info.update({"num_frames": grid_t * self._temporal_patch_size, "H": grid_h * self._patch_size,
                         "W": grid_w * self._patch_size, "merged_patch": self._merged_patch})
        return inputs, info

    @torch.inference_mode()
    def inference(self, video_path: str, prompt: str) -> tuple[str, dict]:
        if self.do_sample:
            set_seed(self.seed)
        inputs, info = self._prepare_inputs(video_path, prompt)
        out = self.model.generate(**inputs, max_new_tokens=self.max_output_tokens, do_sample=self.do_sample,
                                  use_cache=True, return_dict_in_generate=True, **self.gen_kwargs)
        generated = out.sequences[0][inputs["input_ids"].shape[1]:]
        text = self.processor.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return text.strip(), info

    def batch_inference(self, samples: list[tuple[str, str]]) -> tuple[list[str], list[dict]]:
        '''(video_path, prompt) pairs -> (outputs, per-sample infos), one sample at a time.'''
        results = [self.inference(vp, q) for vp, q in tqdm(samples, desc="InternVideo3")]
        return [text for text, _ in results], [info for _, info in results]
