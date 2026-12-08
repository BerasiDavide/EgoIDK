'''Gemma 4 (dense, Gemma4ForConditionalGeneration) on vLLM. vLLM samples the frames; each frame
costs about 66 visual tokens and its resolution is not tunable.'''

import os

os.environ["VIDEO_READER_BACKEND"] = "decord"

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from models.vllm_common import finish_usage, split_channel_thinking  # noqa: E402


class Gemma4:
    RUN_PARAMS = {
        "fps": "fps",
        "num_frames": "nf",
        "enable_thinking": "think",
        "temperature": "t",
        "top_p": "topp",
        "top_k": "topk",
        "min_p": "minp",
        "presence_penalty": "pp",
        "repetition_penalty": "rp",
    }
    EXCLUSIVE_PARAMS = (("fps", "num_frames"),)

    def __init__(
        self,
        model: str = "google/gemma-4-31B-it",
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        skip_special_tokens: bool | None = None,
        seed: int = 42,
        max_output_tokens: int = 1024,
        fps: float | None = 2.0,
        num_frames: int | None = None,
        enable_thinking: bool = False,
        tensor_parallel_size: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
        max_num_batched_tokens: int | None = None,
        allowed_local_media_path: str = "/",
    ):
        '''Sampling knobs left None keep vLLM's default. skip_special_tokens defaults to False on
        thinking runs, so the thought-channel markers survive and the trace can be split off.'''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        self.fps = fps
        self.num_frames = num_frames
        self.enable_thinking = enable_thinking
        if skip_special_tokens is None:
            skip_special_tokens = not enable_thinking
        sampling_kwargs = dict(temperature=temperature, max_tokens=max_output_tokens, seed=seed,
                               skip_special_tokens=skip_special_tokens)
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
        return split_channel_thinking(text, thinking_requested=self.enable_thinking)

    def _media_io_kwargs(self) -> dict:
        if self.num_frames is not None:
            return {"video": {"num_frames": self.num_frames}}
        if self.fps is not None:
            # num_frames=-1 lifts vLLM's default 32-frame cap.
            return {"video": {"fps": self.fps, "num_frames": -1}}
        return {}

    @staticmethod
    def _build_conversation(video_path: str, prompt: str) -> list[dict]:
        return [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "video_url", "video_url": {"url": f"file://{os.path.realpath(video_path)}"}},
        ]}]

    def batch_inference(self, samples: list[tuple[str, str]]) -> tuple[list[str], list[dict]]:
        '''(video_path, prompt) pairs -> (raw outputs, per-sample infos).'''
        outputs = self.llm.chat(
            [self._build_conversation(vp, q) for vp, q in samples],
            sampling_params=self.sampling_params,
            chat_template_content_format="string",
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
        )
        infos = [{"video_path": vp, "usage": finish_usage(out)} for (vp, _), out in zip(samples, outputs)]
        return [out.outputs[0].text for out in outputs], infos
