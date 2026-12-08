'''
--model_args handling: parse key=value pairs, check them against the adapter's constructor, and
render the run settings into the output filename.

An adapter controls its filename part ("slug") with class attributes:
    RUN_PARAMS        {param: alias} always rendered, e.g. fps-2__think-off (None values are skipped)
    SLUG_KEEP_NONE    params rendered as "<alias>-default" when None (vendor default)
    EXCLUSIVE_PARAMS  mutually exclusive groups, e.g. ("fps", "num_frames")
    PARAM_FORMATTERS  {param: callable} custom value rendering
Other passed params are appended, except INFRA_PARAMS, which do not change the outputs.
'''

import ast
import inspect
import re
from collections import Counter

INFRA_PARAMS = {
    "model",
    "tensor_parallel_size",
    "gpu_memory_utilization",
    "allowed_local_media_path",
    "max_model_len",
    "max_output_tokens",
    "max_num_batched_tokens",
    "max_num_seqs",
    "skip_special_tokens",
    "num_preprocess_workers",
    "max_workers",
    "max_retries",
    "project",
    "location",
    "gcs_bucket",
    "gcs_prefix",
    "delete_after_inference",
    "frames_root",
    "batch_root",
    "max_batch_mb",
    "poll_interval",
    "store",
}

_LITERALS = {"true": True, "false": False, "none": None, "null": None}


def parse_model_args(pairs: list[str] | None) -> dict:
    '''["fps=1", "enable_thinking=false"] -> {"fps": 1, "enable_thinking": False}.'''
    parsed = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Malformed --model_args entry '{pair}', expected key=value.")
        key, _, raw = pair.partition("=")
        key, raw = key.strip(), raw.strip()
        if raw.lower() in _LITERALS:
            value = _LITERALS[raw.lower()]
        else:
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                value = raw
        parsed[key] = value
    return parsed


def accepted_params(model_cls) -> dict:
    '''{param: default} for every constructor keyword, base classes included.'''
    params: dict = {}
    for klass in model_cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        for name, param in inspect.signature(init).parameters.items():
            if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            params.setdefault(name, None if param.default is param.empty else param.default)
    return params


def validate_model_args(model_cls, model_args: dict) -> None:
    '''Raise a helpful error if any key is not accepted by the model class.'''
    accepted = accepted_params(model_cls)
    unknown = [k for k in model_args if k not in accepted]
    if unknown:
        raise ValueError(
            f"{model_cls.__name__} does not accept model arg(s) {unknown}.\n"
            f"Accepted: {sorted(accepted)}"
        )
    if "model" in model_args:
        raise ValueError(
            "The 'model' argument is set from --model via the registry; "
            "do not pass it in --model_args."
        )


def resolve_params(model_cls, model_args: dict) -> dict:
    '''Class defaults overridden by model_args, with exclusive groups applied.'''
    resolved = accepted_params(model_cls)
    resolved.update(model_args)

    for group in getattr(model_cls, "EXCLUSIVE_PARAMS", ()):
        passed = [name for name in group if name in model_args]
        if len(passed) > 1:
            raise ValueError(f"Model args {passed} are mutually exclusive; pass only one.")
        if passed:
            for name in group:
                if name != passed[0]:
                    resolved[name] = None
    return resolved


def _format_value(value) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    return re.sub(r"[^A-Za-z0-9.]+", "-", str(value)).strip("-")


def run_slug(model_cls, model_args: dict) -> str:
    '''The run settings as a filename part, e.g. fps-2__think-off__t-0.'''
    resolved = resolve_params(model_cls, model_args)
    formatters = getattr(model_cls, "PARAM_FORMATTERS", {})

    keep_none = getattr(model_cls, "SLUG_KEEP_NONE", ())

    def render(name, alias):
        value = resolved[name]
        # A SLUG_KEEP_NONE param with a formatter names its own None (e.g. GPT's max_side=None -> "native").
        if value is None and not (name in keep_none and name in formatters):
            return f"{alias}-default"
        rendered = formatters[name](value) if name in formatters else _format_value(value)
        return f"{alias}-{rendered}"

    parts = [
        render(name, alias)
        for name, alias in getattr(model_cls, "RUN_PARAMS", {}).items()
        if resolved.get(name) is not None or name in keep_none
    ]
    # Any other passed parameter is appended, so different runs never share a name.
    extras = sorted(
        k for k in model_args
        if k not in getattr(model_cls, "RUN_PARAMS", {}) and k not in INFRA_PARAMS
    )
    parts += [render(k, k) for k in extras]

    return "__".join(parts)


def jsonable(value):
    '''Make a resolved parameter safe to dump into the output metadata.'''
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    return str(value)


def _stats(values: list):
    '''min / median / max of a list of numbers, or None if empty.'''
    if not values:
        return None
    s = sorted(values)
    return {"min": s[0], "median": s[len(s) // 2], "max": s[-1]}


def summarize_video_infos(videos_infos: list[dict] | None) -> dict:
    '''Aggregate the per-video infos of a run (frames, tokens per frame, API usage) for its metadata.'''
    # A Qwen frame of W x H pixels carries (W/mp)*(H/mp) tokens, mp = patch side x 2 (merge).
    MERGED_PATCH_DEFAULT = 28

    infos = [i for i in (videos_infos or []) if isinstance(i, dict)]

    def collect(*keys):
        out = []
        for info in infos:
            for key in keys:
                if info.get(key) is not None:
                    out.append(info[key])
                    break
        return out

    frames = collect("num_frames", "num_frames_sent")
    res_infos = [info for info in infos
                 if info.get("W") is not None and info.get("H") is not None]
    res_pairs = [(info["W"], info["H"]) for info in res_infos]

    summary = {
        "num_videos": len(infos),
        "frames_reported": len(frames),
        "actual_num_frames": _stats(frames),
    }
    # Tokens per frame: reported directly (Qwen3.5), or derived from the frame size.
    tpf = []
    for info in infos:
        if info.get("tokens_per_frame") is not None:
            tpf.append(info["tokens_per_frame"])
        elif info.get("W") is not None and info.get("H") is not None:
            mp = info.get("merged_patch", MERGED_PATCH_DEFAULT)
            tpf.append((info["W"] // mp) * (info["H"] // mp))
    if tpf:
        summary["tokens_per_frame"] = _stats(tpf)

    # API token usage (Gemini): total and spread per sample.
    usages = [info["usage"] for info in infos if isinstance(info.get("usage"), dict)]
    if usages:
        keys = sorted({k for u in usages for k, v in u.items() if isinstance(v, (int, float))})
        summary["usage"] = {
            k: {"total": sum(vals), **_stats(vals)}
            for k in keys
            for vals in [[u[k] for u in usages if isinstance(u.get(k), (int, float))]]
        }
        reasons = [u["finish_reason"] for u in usages if u.get("finish_reason") is not None]
        if reasons:
            summary["usage"]["finish_reason"] = dict(Counter(reasons))

    if res_pairs:
        res = sorted(set(res_pairs))
        if len(res) <= 12:
            summary["actual_resolutions"] = [f"{w}x{h}" for w, h in res]
        else:
            by_area = sorted(res, key=lambda wh: wh[0] * wh[1])
            summary["actual_resolutions"] = {
                "distinct": len(res),
                "min": f"{by_area[0][0]}x{by_area[0][1]}",
                "max": f"{by_area[-1][0]}x{by_area[-1][1]}",
            }
    return summary
