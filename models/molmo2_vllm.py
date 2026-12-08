'''Molmo2 (Ai2) on vLLM. vLLM's molmo2 loader samples the frames at fps (its max_fps), capped at num_frames
(the two combine), always keeping the last frame; each frame costs about 81 visual tokens.'''

import os

os.environ["VIDEO_READER_BACKEND"] = "decord"

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


class Molmo2:
    RUN_PARAMS = {
        "fps": "fps",
        "num_frames": "nf",
        "temperature": "t",
    }

    def __init__(
        self,
        model: str = "allenai/Molmo2-8B",
        temperature: float = 0.0,
        seed: int = 42,
        max_output_tokens: int = 1024,
        fps: float = 2.0,
        num_frames: int = 64,
        tensor_parallel_size: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
        max_num_seqs: int | None = None,
        allowed_local_media_path: str = "/",
    ):
        '''num_frames caps the sampled frames (64 covers a 20 s clip at 2 fps). Lower max_num_seqs if
        many frames per clip exhaust host memory.'''
        self.fps = fps
        self.num_frames = num_frames
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        self.llm = LLM(
            model=model,
            dtype="bfloat16",  # weights are stored in fp32
            trust_remote_code=True,  # for the HF processor
            max_model_len=max_model_len,
            # A video cannot be split across prefill chunks: fit all its frame tokens (~95 each).
            max_num_batched_tokens=max(8192, num_frames * 96),
            **({"max_num_seqs": max_num_seqs} if max_num_seqs is not None else {}),
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            # Profile memory at the frames actually sampled, not the native 384.
            limit_mm_per_prompt={"video": {"count": 1, "num_frames": num_frames}},
            allowed_local_media_path=allowed_local_media_path,
            media_io_kwargs={"video": {"video_backend": "molmo2", "frame_sample_mode": "uniform_last_frame",
                                       "max_fps": fps, "num_frames": num_frames}},
        )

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
        )
        return [out.outputs[0].text for out in outputs], [{"video_path": vp} for vp, _ in samples]
