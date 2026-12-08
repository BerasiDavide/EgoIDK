'''GPT models through the OpenAI Batch API (half price, finishes within 24 h); needs OPENAI_API_KEY.

GPT takes images, not video: a clip is sent as its frames, read from data/frames_fps<fps>_<max_side>px/
(`python -m utils.video_utils` extracts them; missing ones are extracted on the fly). Batch files and
state live in results/openai_batches/<model>/<run hash>/, so rerunning the same command after an
interruption reattaches to the submitted batches. Unset settings keep the vendor defaults.'''

import base64
import hashlib
import json
import os
import time
from typing import Callable, List, Optional, Tuple

from openai import OpenAI

from models.vllm_common import split_think_tags

# The Batch API input-file limit is 200 MB; stay a little below it.
MAX_BATCH_MB = 190
# Batch statuses after which a batch no longer changes.
TERMINAL_STATUSES = ("completed", "failed", "expired", "cancelled")


class GPTBatchBase:
    """Request building, batch submission and polling, and result parsing."""

    def __init__(
        self,
        model: str = "gpt-6-luna",
        system_instruction: Optional[str] = None,
        reasoning_effort: Optional[str] = None,   # None = model default
        reasoning_summary: Optional[str] = None,  # "auto"|"concise"|"detailed": summaries go to model_thinking
        temperature: Optional[float] = None,      # only accepted with reasoning_effort="none"
        max_output_tokens: Optional[int] = None,  # includes reasoning tokens
        store: bool = False,
        batch_root: str = "results/openai_batches",
        max_batch_mb: int = MAX_BATCH_MB,
        poll_interval: int = 60,
        max_retries: int = 2,                     # extra batch rounds for requests that errored
    ):
        self.model = model
        self.system_instruction = system_instruction
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.store = store
        self.batch_root = batch_root
        self.max_batch_mb = max_batch_mb
        self.poll_interval = poll_interval
        self.max_retries = max_retries
        self.client = OpenAI()

    def _request_settings(self) -> dict:
        """Body fields other than the input. Unset knobs are left out, i.e. vendor defaults."""
        settings: dict = {"model": self.model, "store": self.store}
        reasoning = {}
        if self.reasoning_effort is not None:
            reasoning["effort"] = self.reasoning_effort
        if self.reasoning_summary is not None:
            reasoning["summary"] = self.reasoning_summary
        if reasoning:
            settings["reasoning"] = reasoning
        if self.system_instruction:
            settings["instructions"] = self.system_instruction
        if self.temperature is not None:
            settings["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            settings["max_output_tokens"] = self.max_output_tokens
        return settings

    def _run_settings(self) -> dict:
        """Every setting that changes the requests, hashed (with the samples) into the run directory name."""
        return self._request_settings()

    def _body(self, content: list) -> dict:
        return {**self._request_settings(), "input": [{"role": "user", "content": content}]}

    def _parse_body(self, body: dict) -> Tuple[str, dict]:
        """(text, usage) from a /v1/responses body; reasoning summaries, if any, as a <think> block."""
        answer, refusals, summaries = [], [], []
        for item in body.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        answer.append(part.get("text", ""))
                    elif part.get("type") == "refusal":
                        refusals.append(part.get("refusal", ""))
            elif item.get("type") == "reasoning":
                summaries += [s.get("text", "") for s in item.get("summary") or []]

        text = "".join(answer)
        if not text and refusals:
            text = "[REFUSAL] " + " ".join(refusals)
        if summaries:
            text = "<think>" + "\n\n".join(summaries) + "</think>" + text

        u = body.get("usage") or {}
        incomplete = (body.get("incomplete_details") or {}).get("reason")
        usage = {
            "input_tokens": u.get("input_tokens"),
            "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens"),
            "output_tokens": u.get("output_tokens"),
            "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "total_tokens": u.get("total_tokens"),
            # MAX_TOKENS flags the sample truncated.
            "finish_reason": "MAX_TOKENS" if incomplete == "max_output_tokens" else (incomplete or body.get("status")),
        }
        return text, usage

    def split_thinking(self, text: str):
        return split_think_tags(text)

    def _run_batch(self, n: int, build_body: Callable[[int], dict], sample_keys: List[str]) -> List[Tuple[str, Optional[dict]]]:
        """Run n requests through the Batch API; [(text, usage)] in input order, ("[ERROR] ...", None)
        for a failed one. The settings and sample_keys name the run directory, for reattaching."""
        settings = self._run_settings()
        run_hash = hashlib.sha256(json.dumps([settings, sample_keys], sort_keys=True).encode()).hexdigest()[:16]
        work_dir = os.path.join(self.batch_root, self.model, run_hash)
        state_path = os.path.join(work_dir, "state.json")
        os.makedirs(work_dir, exist_ok=True)

        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)
            # Guard against reattaching to a run made with different settings.
            if state.get("settings", settings) != settings:
                raise RuntimeError(f"{work_dir} was run with {state['settings']}, not {settings}")
            print(f"Reattaching to batch run {work_dir}")
        else:
            state = {"model": self.model, "settings": settings, "num_requests": n, "round": 0,
                     "parts": self._write_parts(work_dir, n, build_body, prefix="part")}
            self._save_state(state_path, state)
            print(f"Wrote {len(state['parts'])} batch input file(s) for {n} requests to {work_dir}")

        while True:
            self._advance(work_dir, state, state_path)
            if all(p["status"] == "done" for p in state["parts"]):
                results = self._collect(work_dir, state)
                failed = [i for i in range(n) if results[i][1] is None]
                if not failed or state["round"] >= self.max_retries:
                    break
                state["round"] += 1
                print(f"{len(failed)} request(s) failed; retry round {state['round']}/{self.max_retries}")
                state["parts"] += self._write_parts(work_dir, len(failed), lambda j: build_body(failed[j]),
                                                    prefix=f"retry{state['round']}", ids=failed)
                self._save_state(state_path, state)
                continue
            time.sleep(self.poll_interval)

        counts = sum(usage is not None for _, usage in results.values())
        print(f"Batch run finished: {counts}/{n} requests succeeded")
        return [results[i] for i in range(n)]

    def _write_parts(self, work_dir, n, build_body, prefix, ids=None) -> list:
        """Write the requests as JSONL files of at most max_batch_mb each. custom_id = request index."""
        ids = list(range(n)) if ids is None else ids
        limit = self.max_batch_mb * 1024 * 1024
        parts, f, size = [], None, 0
        for j, i in enumerate(ids):
            line = json.dumps({"custom_id": f"req-{i}", "method": "POST", "url": "/v1/responses",
                               "body": build_body(j)}) + "\n"
            nbytes = len(line.encode())
            if f is None or size + nbytes > limit:
                if f is not None:
                    f.close()
                name = f"{prefix}_{len(parts):03d}.jsonl"
                parts.append({"name": name, "num_requests": 0, "file_id": None, "batch_id": None, "status": "pending"})
                f, size = open(os.path.join(work_dir, name), "w"), 0
            f.write(line)
            size += nbytes
            parts[-1]["num_requests"] += 1
        if f is not None:
            f.close()
        return parts

    def _advance(self, work_dir, state, state_path):
        """One polling step: submit pending parts, update submitted ones, download finished ones."""
        for part in state["parts"]:
            if part["status"] == "submitted":
                batch = self.client.batches.retrieve(part["batch_id"])
                counts = batch.request_counts
                print(f"  {part['name']}: {batch.status}"
                      + (f" ({counts.completed}/{counts.total} done, {counts.failed} failed)" if counts else ""))
                if batch.status == "failed":
                    errors = [e.code for e in (batch.errors.data if batch.errors else [])]
                    others = sum(p["status"] == "submitted" for p in state["parts"]) - 1
                    if "token_limit_exceeded" in errors and others > 0:
                        # Too many prompt tokens already queued for this model: resubmit once fewer
                        # batches are running than now.
                        part.update(status="pending", batch_id=None, wait_below=others)
                        print(f"  {part['name']}: enqueued-token limit reached, will resubmit later")
                    elif "token_limit_exceeded" in errors:
                        raise RuntimeError(f"{part['name']} alone exceeds the model's enqueued-token limit; "
                                           f"rerun with a smaller max_batch_mb")
                    else:
                        raise RuntimeError(f"Batch {part['batch_id']} ({part['name']}) failed: "
                                           f"{batch.errors.data if batch.errors else 'no details'}")
                elif batch.status in TERMINAL_STATUSES:
                    for kind, file_id in (("output", batch.output_file_id), ("errors", batch.error_file_id)):
                        if file_id:
                            path = os.path.join(work_dir, part["name"].replace(".jsonl", f".{kind}.jsonl"))
                            with open(path, "w") as f:
                                f.write(self.client.files.content(file_id).text)
                    part["status"] = "done"
                self._save_state(state_path, state)

        active = [p for p in state["parts"] if p["status"] == "submitted"]
        for part in state["parts"]:
            if part["status"] != "pending" or len(active) >= part.get("wait_below", len(active) + 1):
                continue
            if part["file_id"] is None:
                with open(os.path.join(work_dir, part["name"]), "rb") as f:
                    part["file_id"] = self.client.files.create(file=f, purpose="batch").id
            batch = self.client.batches.create(
                input_file_id=part["file_id"], endpoint="/v1/responses", completion_window="24h",
                metadata={"run": os.path.basename(work_dir), "part": part["name"]},
            )
            part.update(status="submitted", batch_id=batch.id)
            part.pop("wait_below", None)
            active.append(part)
            print(f"  {part['name']}: submitted as {batch.id} ({part['num_requests']} requests)")
            self._save_state(state_path, state)

    def _collect(self, work_dir, state) -> dict:
        """{request index: (text, usage)} over all downloaded files; later rounds override earlier ones."""
        results = {i: ("[ERROR] no result", None) for i in range(state["num_requests"])}
        for part in state["parts"]:
            for kind in ("errors", "output"):
                path = os.path.join(work_dir, part["name"].replace(".jsonl", f".{kind}.jsonl"))
                if not os.path.exists(path):
                    continue
                with open(path) as f:
                    for line in f:
                        rec = json.loads(line)
                        i = int(rec["custom_id"].split("-", 1)[1])
                        if results[i][1] is not None:  # an earlier part already succeeded
                            continue
                        response = rec.get("response") or {}
                        body = response.get("body") or {}
                        if rec.get("error") or response.get("status_code") != 200 or body.get("error"):
                            err = rec.get("error") or body.get("error") or {}
                            results[i] = (f"[ERROR] {err.get('code')}: {err.get('message')}", None)
                        else:
                            results[i] = self._parse_body(body)
        return results

    @staticmethod
    def _save_state(path, state):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, path)


class GPT(GPTBatchBase):
    """Video GPT: each clip is sent as "Here are N frames sampled in order from a video:", the frames, the prompt."""

    RUN_PARAMS = {
        "fps": "fps",
        "max_side": "px",
        "detail": "detail",
        "reasoning_effort": "effort",
        "temperature": "t",
    }
    # None = native resolution / vendor default, named in the filename.
    SLUG_KEEP_NONE = ("max_side", "detail", "reasoning_effort")
    PARAM_FORMATTERS = {"max_side": lambda v: "native" if v is None else str(v)}

    def __init__(
        self,
        fps: float = 2.0,
        max_side: Optional[int] = 768,      # longest frame side in px; None = native resolution
        detail: Optional[str] = None,       # input_image detail; None = API default (auto)
        frames_root: str = "data",
        **base_kwargs,
    ):
        super().__init__(**base_kwargs)
        self.fps = fps
        self.max_side = max_side
        self.detail = detail
        self.frames_dir = os.path.join(
            frames_root, f"frames_fps{fps:g}" + (f"_{max_side}px" if max_side else ""))

    def _frames(self, video_path: str) -> Tuple[dict, str]:
        """A clip's frames.json and directory; the frames are extracted first if missing."""
        clip_id = os.path.splitext(os.path.basename(video_path))[0]
        clip_dir = os.path.join(self.frames_dir, clip_id)
        meta_path = os.path.join(clip_dir, "frames.json")
        if not os.path.exists(meta_path):
            from utils.video_utils import extract_frames
            print(f"  extracting frames for {clip_id} into {clip_dir}")
            extract_frames(video_path, clip_dir, fps=self.fps, max_side=self.max_side)
        with open(meta_path) as f:
            meta = json.load(f)
        if meta["fps"] != self.fps or meta["max_side"] != self.max_side:
            raise ValueError(f"{meta_path} has fps={meta['fps']}, max_side={meta['max_side']}; "
                             f"expected fps={self.fps}, max_side={self.max_side}")
        return meta, clip_dir

    def _run_settings(self) -> dict:
        # detail is set per image, so it is added to the hashed settings here.
        settings = super()._run_settings()
        return settings if self.detail is None else {**settings, "detail": self.detail}

    def _image(self, path: str) -> dict:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        image = {"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}"}
        if self.detail is not None:
            image["detail"] = self.detail
        return image

    def _content(self, video_path: str, prompt: str) -> list:
        meta, clip_dir = self._frames(video_path)
        content: list = [{"type": "input_text",
                          "text": f"Here are {len(meta['frames'])} frames sampled in order from a video:"}]
        content += [self._image(os.path.join(clip_dir, name)) for name in meta["frames"]]
        content.append({"type": "input_text", "text": prompt})
        return content

    def batch_inference(self, samples: List[Tuple[str, str]]) -> Tuple[List[str], List[dict]]:
        """(video_path, prompt) pairs -> (outputs, infos), blocking until every batch has finished."""
        metas = [self._frames(video_path)[0] for video_path, _ in samples]
        sample_keys = [json.dumps([meta["frames"], meta["frame_indices"], meta["size"], prompt])
                       + os.path.basename(video_path)
                       for meta, (video_path, prompt) in zip(metas, samples)]
        results = self._run_batch(
            len(samples),
            build_body=lambda i: self._body(self._content(*samples[i])),
            sample_keys=sample_keys,
        )
        texts, infos = [], []
        for (text, usage), meta, (video_path, _) in zip(results, metas, samples):
            texts.append(text)
            info = {"video_path": video_path, "num_frames_sent": len(meta["frames"]),
                    "frame_size": f"{meta['size'][0]}x{meta['size'][1]}"}
            if usage is not None:
                info["usage"] = usage
            infos.append(info)
        return texts, infos
