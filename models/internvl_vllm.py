'''InternVL3.5 on vLLM (official InternVLChatModel checkpoints, not the -HF ones). vLLM samples the
frames; each frame is one 448x448 tile (256 tokens). Thinking is enabled with the R1 system prompt.'''

import os

os.environ["VIDEO_READER_BACKEND"] = "decord"

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from models.vllm_common import finish_usage, split_think_tags  # noqa: E402

# InternVL3.5's thinking-mode system prompt, verbatim from the model card.
R1_SYSTEM_PROMPT = (
    "You are an AI assistant that rigorously follows this response protocol:\n\n"
    "1. First, conduct a detailed analysis of the question. Consider different "
    "angles, potential solutions, and reason through the problem step-by-step. "
    "Enclose this entire thinking process within <think> and </think> tags.\n\n"
    "2. After the thinking section, provide a clear, concise, and direct answer to "
    "the user's question. Separate the answer from the think section with a newline.\n\n"
    "Ensure that the thinking process is thorough but remains focused on the query. "
    "The final answer should be standalone and not reference the thinking section."
)


class InternVL:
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
        model: str = "OpenGVLab/InternVL3_5-8B",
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
        tensor_parallel_size: int = torch.cuda.device_count(),
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 32768,
        max_num_batched_tokens: int | None = None,
        allowed_local_media_path: str = "/",
    ):
        '''Sampling knobs left None keep vLLM's default. max_num_batched_tokens also sizes the encoder
        cache; raise it if one clip's visual tokens exceed it (high fps).'''
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either fps or num_frames, not both.")
        self.fps = fps
        self.num_frames = num_frames
        self.enable_thinking = enable_thinking
        sampling_kwargs = dict(temperature=temperature, max_tokens=max_output_tokens, seed=seed)
        for name, value in (("top_p", top_p), ("top_k", top_k), ("min_p", min_p),
                            ("presence_penalty", presence_penalty), ("repetition_penalty", repetition_penalty)):
            if value is not None:
                sampling_kwargs[name] = value
        self.sampling_params = SamplingParams(**sampling_kwargs)
        self.llm = LLM(
            model=model,
            trust_remote_code=True,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            limit_mm_per_prompt={"video": 1},
            allowed_local_media_path=allowed_local_media_path,
            media_io_kwargs=self._media_io_kwargs(),
        )

    def split_thinking(self, text: str):
        # InternVL may skip the <think> block and answer directly: that is an answer, not a
        # truncation (a cut-off generation is flagged from its stop reason instead).
        split = split_think_tags(text, thinking_requested=self.enable_thinking)
        if split.truncated and "<think>" not in text and "</think>" not in text:
            return split._replace(truncated=False)
        return split

    def _media_io_kwargs(self) -> dict:
        if self.num_frames is not None:
            return {"video": {"num_frames": self.num_frames}}
        if self.fps is not None:
            # num_frames=-1 lifts vLLM's default 32-frame cap.
            return {"video": {"fps": self.fps, "num_frames": -1}}
        return {}

    def _build_conversation(self, video_path: str, prompt: str) -> list[dict]:
        messages = [{"role": "system", "content": R1_SYSTEM_PROMPT}] if self.enable_thinking else []
        messages.append({"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "video_url", "video_url": {"url": f"file://{os.path.realpath(video_path)}"}},
        ]})
        return messages

    def batch_inference(self, samples: list[tuple[str, str]]) -> tuple[list[str], list[dict]]:
        '''(video_path, prompt) pairs -> (raw outputs, per-sample infos).'''
        outputs = self.llm.chat(
            [self._build_conversation(vp, q) for vp, q in samples],
            sampling_params=self.sampling_params,
            # "string" makes vLLM insert InternVL's <video> placeholder; the shipped template drops video_url.
            chat_template_content_format="string",
        )
        infos = [{"video_path": vp, "usage": finish_usage(out)} for (vp, _), out in zip(samples, outputs)]
        return [out.outputs[0].text for out in outputs], infos
