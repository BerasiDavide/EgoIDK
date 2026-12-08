'''Gemini on Vertex AI: GeminiLLM (text only: the judge and the blind baseline) and Gemini (video).

Authenticate with `gcloud auth application-default login`. GOOGLE_CLOUD_PROJECT names the Vertex AI
project; video clips are uploaded to the GCS bucket EGOIDK_GCS_BUCKET (Vertex has no file API) and
deleted after use. Both can also be passed in --model_args (project=..., gcs_bucket=...).'''

import os
import random
import re
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, List, Optional, Tuple

from google import genai
from google.cloud import storage
from google.genai import types
from tqdm import tqdm

from models.vllm_common import split_think_tags


class GeminiVertexBase:
    '''Client setup and concurrent, retrying generate_content calls.'''

    def __init__(
        self,
        project: Optional[str] = None,
        location: str = "global",
        model: str = "gemini-3.5-flash",
        system_instruction: Optional[str] = None,
        thinking_level: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        seed: int = 42,
        max_workers: int = 8,
        max_retries: int = 5,
    ):
        '''Every generation setting left None keeps the API default.
        thinking_level: "minimal" | "low" | "medium" | "high". temperature: 0 is greedy.
        media_resolution: "low" | "medium" | "high" (tokens per frame).'''
        project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError("Set GOOGLE_CLOUD_PROJECT (or pass project=...) to the Vertex AI project to bill.")
        self.project = project
        self.model = model
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.client = genai.Client(vertexai=True, project=project, location=location)
        self.config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            seed=seed,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None,
            media_resolution=(getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{media_resolution.upper()}")
                              if media_resolution else None),
        )

    def _generate_content_with_retry(self, contents, label: str = ""):
        '''One generate_content call, retried with backoff on transient errors (429, 503, spurious
        400s, dropped connections). Returns the response, or an "[ERROR] ..." string.'''
        for attempt in range(self.max_retries):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=self.config)
            except Exception as e:
                err = str(e)
                transient = ("503" in err or "UNAVAILABLE" in err or "429" in err or "RESOURCE_EXHAUSTED" in err
                             or ("400" in err and "INVALID_ARGUMENT" in err) or "disconnected" in err.lower())
                if transient and attempt < self.max_retries - 1:
                    suggested = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", err)
                    wait = float(suggested.group(1)) if suggested else 2 ** attempt + random.uniform(0, 1)
                    print(f"\n  [{err[:40]}] {label}: retry {attempt + 1}/{self.max_retries - 1} in {wait:.1f}s")
                    time.sleep(wait)
                else:
                    print(f"\n  [FAILED] {label}: {e}")
                    return f"[ERROR] {e}"

    def _run_batch(self, items: list, build_contents: Callable, desc: str) -> List[str]:
        '''Text outputs for build_contents(item) over items, concurrently, in input order.'''
        def run(item):
            out = self._generate_content_with_retry(build_contents(item), str(item)[:60])
            return out if isinstance(out, str) else out.text
        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(run, item): i for i, item in enumerate(items)}
            for future in tqdm(as_completed(futures), total=len(items), desc=desc):
                try:
                    results[futures[future]] = future.result()
                except Exception as e:
                    results[futures[future]] = f"[ERROR] {e}"
        return results


class GeminiLLM(GeminiVertexBase):
    '''Text-only Gemini.'''

    RUN_PARAMS = {"thinking_level": "think", "temperature": "t"}
    SLUG_KEEP_NONE = ("temperature", "thinking_level")  # None = API default, named "default"

    def batch_inference(self, prompts: List[str]) -> List[str]:
        return self._run_batch(prompts, build_contents=lambda p: p, desc="Gemini text")


class Gemini(GeminiVertexBase):
    '''Video Gemini, on clips uploaded to GCS.'''

    RUN_PARAMS = {
        "fps": "fps",
        "thinking_level": "think",
        "media_resolution": "res",
        "media_processing": "mp",
        "temperature": "t",
    }
    SLUG_KEEP_NONE = ("temperature", "thinking_level")
    NAVIGATION_STEP = "[navigation step]"  # an opaque agentic step, as shown in model_thinking

    def __init__(
        self,
        gcs_bucket: Optional[str] = None,
        gcs_prefix: str = "clips",
        fps: Optional[float] = 2.0,
        remove_audio: bool = True,
        delete_after_inference: bool = True,
        media_processing: Optional[str] = None,
        include_thoughts: bool = False,
        **base_kwargs,
    ):
        '''fps: frame sampling rate; None keeps the API default (1 fps). Agentic runs take fps=None.
        media_processing: "static" | "agentic" (the model loads frames itself).
        include_thoughts: record Gemini's thought summaries in model_thinking.'''
        super().__init__(**base_kwargs)
        if media_processing is not None:
            media_processing = media_processing.upper()
            if media_processing not in ("STATIC", "AGENTIC"):
                raise ValueError(f"media_processing must be 'static' or 'agentic', got {media_processing!r}")
        self.media_processing = media_processing
        self.include_thoughts = include_thoughts
        if include_thoughts:
            thinking = self.config.thinking_config or types.ThinkingConfig()
            self.config.thinking_config = thinking.model_copy(update={"include_thoughts": True})
        gcs_bucket = gcs_bucket or os.environ.get("EGOIDK_GCS_BUCKET")
        if not gcs_bucket:
            raise ValueError("Set EGOIDK_GCS_BUCKET (or pass gcs_bucket=...) to a GCS bucket for the clip uploads.")
        self.gcs_bucket = gcs_bucket
        self.gcs_prefix = gcs_prefix
        self.fps = fps
        self.remove_audio = remove_audio
        self.delete_after_inference = delete_after_inference
        self._bucket = storage.Client(project=self.project).bucket(gcs_bucket)

    def _upload_to_gcs(self, video_path: str) -> str:
        upload_path = video_path
        if self.remove_audio:
            upload_path = os.path.join("/tmp", f"{uuid.uuid4().hex}_{os.path.basename(video_path)}")
            subprocess.run(["ffmpeg", "-i", video_path, "-an", "-c:v", "copy", upload_path, "-y"],
                           check=True, capture_output=True)
        blob_name = f"{self.gcs_prefix}/{uuid.uuid4().hex}_{os.path.basename(upload_path)}"
        self._bucket.blob(blob_name).upload_from_filename(upload_path)
        if upload_path != video_path:
            os.remove(upload_path)
        return f"gs://{self.gcs_bucket}/{blob_name}"

    def _infer_one(self, video_path: str, prompt: str) -> Tuple[str, dict]:
        try:
            gcs_uri = self._upload_to_gcs(video_path)
        except Exception as e:
            return f"[ERROR] upload failed: {e}", {"video_path": video_path, "gcs_uri": None}
        contents = types.Content(role="user", parts=[
            types.Part(file_data=types.FileData(file_uri=gcs_uri, mime_type="video/mp4"),
                       video_metadata=types.VideoMetadata(fps=self.fps) if self.fps else None,
                       media_processing=self.media_processing),
            types.Part(text=prompt),
        ])
        out = self._generate_content_with_retry(contents, label=video_path)
        if self.delete_after_inference:
            try:
                self._bucket.blob(gcs_uri.removeprefix(f"gs://{self.gcs_bucket}/")).delete()
            except Exception as e:
                print(f"  [WARNING] Failed to delete {gcs_uri}: {e}")
        info = {"video_path": video_path, "gcs_uri": gcs_uri}
        if isinstance(out, str):
            return out, info
        info["usage"] = self._usage_info(out)
        return self._response_text(out), info

    def _parts(self, response) -> list:
        candidates = response.candidates or []
        return (candidates[0].content.parts or []) if candidates and candidates[0].content else []

    def _response_text(self, response) -> str:
        '''The answer, preceded by <think>thought summaries</think> when include_thoughts is on.'''
        if not self.include_thoughts:
            return response.text
        trace, answer = [], []
        for p in self._parts(response):
            if p.thought and p.text:
                trace.append(p.text.strip())
            elif p.text is not None:
                answer.append(p.text)
            elif self.media_processing == "AGENTIC":
                trace.append(self.NAVIGATION_STEP)
        return ("<think>" + "\n\n".join(trace) + "</think>" if trace else "") + "".join(answer)

    def split_thinking(self, text: str):
        return split_think_tags(text)

    def _usage_info(self, response) -> dict:
        '''Token counts and stop reason. Agentic runs count the video in tool_use_prompt_tokens;
        MAX_TOKENS flags the sample truncated.'''
        u = response.usage_metadata
        usage = {
            "prompt_tokens": getattr(u, "prompt_token_count", None),
            "tool_use_prompt_tokens": getattr(u, "tool_use_prompt_token_count", None),
            "thoughts_tokens": getattr(u, "thoughts_token_count", None),
            "candidates_tokens": getattr(u, "candidates_token_count", None),
            "total_tokens": getattr(u, "total_token_count", None),
        }
        candidates = response.candidates or []
        reason = candidates[0].finish_reason if candidates else None
        usage["finish_reason"] = getattr(reason, "name", reason)
        if self.media_processing == "AGENTIC":
            usage["agentic_steps"] = sum(1 for p in self._parts(response) if p.text is None)
        return usage

    def batch_inference(self, samples: List[Tuple[str, str]]) -> Tuple[List[str], List[dict]]:
        '''(video_path, prompt) pairs -> (outputs, per-sample infos), concurrently, in input order.'''
        results, infos = [None] * len(samples), [None] * len(samples)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._infer_one, vp, q): i for i, (vp, q) in enumerate(samples)}
            for future in tqdm(as_completed(futures), total=len(samples), desc="Gemini video"):
                i = futures[future]
                try:
                    results[i], infos[i] = future.result()
                except Exception as e:
                    results[i], infos[i] = f"[ERROR] {e}", {"video_path": samples[i][0]}
        return results, infos
