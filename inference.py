'''
Run a model on EgoIDK and save its responses to results/<model>/egoidk/<run>.json.

--model_args are key=value pairs passed to the model class in models/ (e.g. fps=4
enable_thinking=true); the output filename records the prompt and every run setting.
Defaults: 2 fps for every model; open models decode greedily with thinking off, API models keep the
vendor's defaults.
--no_video runs the text-only (blind) baseline: the model sees only the prompt.

    python inference.py --model qwen35_9b
    python inference.py --model gemini-3.7-flash --no_video --model_args thinking_level=medium
'''

import os

# Set before vLLM is imported: decord reads the videos, single-process vLLM keeps scheduling deterministic.
os.environ["VIDEO_READER_BACKEND"] = "decord"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import datetime  # noqa: E402
import json  # noqa: E402
from argparse import ArgumentParser  # noqa: E402

from benchmark import BENCH_FILE, PROMPT_TEMPLATES, EgoIDK  # noqa: E402
from models import available_models, get_text_model_class, get_video_model_class, resolve_checkpoint  # noqa: E402
from models.args import (  # noqa: E402
    jsonable,
    parse_model_args,
    resolve_params,
    run_slug,
    summarize_video_infos,
    validate_model_args,
)
from models.vllm_common import ThinkingSplit  # noqa: E402
from utils.helpers import check_if_overwrite, save_json_list  # noqa: E402

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--model", required=True, help=f"Model name. Available: {available_models()}")
    parser.add_argument("--model_args", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Model constructor arguments; only non-default values are needed")
    parser.add_argument("--prompt", default="hint", choices=sorted(PROMPT_TEMPLATES))
    parser.add_argument("--no_video", action="store_true", help="Text-only baseline: no video input")
    parser.add_argument("--data_file", default=BENCH_FILE)
    parser.add_argument("--video_root", default=None, help="Directory with the clips (default: data/clips)")
    parser.add_argument("--unanswerable_only", action="store_true", help="Only unanswerable questions (for diagnosis)")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions (for testing)")
    parser.add_argument("--tag", default=None, help="Suffix for the output filename")
    parser.add_argument("-ow", "--overwrite", action="store_true", help="Overwrite an existing output file")
    args = parser.parse_args()

    # Resolve the model and its arguments first, so a typo fails before anything is loaded.
    model_cls = (get_text_model_class if args.no_video else get_video_model_class)(args.model)
    if model_cls is None:
        raise NotImplementedError(f"Model {args.model} is not supported{' without video' * args.no_video}.")
    model_args = parse_model_args(args.model_args)
    validate_model_args(model_cls, model_args)
    init_kwargs = {**resolve_params(model_cls, model_args), "model": resolve_checkpoint(args.model)}

    bench = EgoIDK(data_file=args.data_file, video_root=args.video_root, prompt_template=args.prompt)
    parts = [args.prompt, "no-video" if args.no_video else None, run_slug(model_cls, model_args),
             f"limit-{args.limit}" if args.limit is not None else None, args.tag]
    output_path = f"results/{args.model}/{bench.name}/{'__'.join(p for p in parts if p)}.json"
    check_if_overwrite(output_path, overwrite=args.overwrite)

    if not args.no_video:
        bench.check_videos()
    items = [bench[i] for i in range(len(bench))]
    if args.unanswerable_only:
        items = [item for item in items if not item["answerable"]]
    items = items[:args.limit]
    print(f"{len(items)} questions, model {args.model} with:\n{json.dumps(jsonable(init_kwargs), indent=2)}")
    print(f"Writing to {output_path}")

    model = model_cls(**init_kwargs)
    if args.no_video:
        outputs, infos = model.batch_inference([item["prompt"] for item in items]), []
    else:
        outputs, infos = model.batch_inference([(item["video_path"], item["prompt"]) for item in items])

    records = []
    for item, raw, info in zip(items, outputs, infos or [None] * len(items)):
        # Thinking models: keep the reasoning trace out of model_response, which is what the judge reads.
        splitter = getattr(model, "split_thinking", None)
        split = splitter(raw) if splitter else ThinkingSplit(None, raw, False)
        record = {"model_response": split.answer}
        if split.thinking is not None:
            record["model_thinking"] = split.thinking
        usage = info.get("usage") if isinstance(info, dict) else None
        if isinstance(usage, dict):
            record["usage"] = usage
        # Cut off before answering (output-token limit): scored as a wrong answer, not judged.
        if split.truncated or (usage or {}).get("finish_reason") == "MAX_TOKENS":
            record["truncated"] = True
        records.append({**record, "model": args.model, **item})

    save_json_list(records, output_path, metadata={
        "model": args.model,
        "model_args": jsonable(model_args),
        "resolved_model_args": jsonable(init_kwargs),
        "video_info_summary": summarize_video_infos(infos),
        "prompt_template": args.prompt,
        "no_video": args.no_video,
        "num_samples": len(records),
        "date": datetime.datetime.now().isoformat(),
    })
