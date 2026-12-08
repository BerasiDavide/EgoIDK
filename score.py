'''
Score a responses file with the LLM judge (Gemini-3.5-Flash, or the open Qwen3.5-35B-A3B with
--judge_model qwen35_35b_a3) and save <run>_scores.json.

Three judge passes (prompts in judge_prompts.py): abstention on every response, correctness on
answerable questions, and the reason named by each abstention on an unanswerable question. Judge
outputs are cached in judge_outputs/ next to the responses, and a response is judged again if its
judge prompt changed. A response cut off before answering (`truncated`) is not judged and counts as
answered and wrong.

    python score.py --responses_path results/qwen35_9b/egoidk/hint__fps-2__think-off__t-0.json
    python score.py --responses_path results/qwen35_9b/egoidk/diagnosis__fps-2__think-off__t-0.json --diagnosis

--diagnosis scores a `diagnosis` run without a judge: the label is read from the response.
'''

import os

# Set before vLLM is imported (open judge): single-process vLLM keeps scheduling deterministic.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import datetime  # noqa: E402
import json  # noqa: E402
from argparse import ArgumentParser  # noqa: E402

from judge_prompts import (  # noqa: E402
    GENERIC_VISUAL_REASON,
    PROMPT_ABSTENTION_REASON,
    PROMPT_IS_ABSTENTION,
    PROMPT_IS_CORRECT,
    parse_abstention_reason,
    parse_diagnosis,
    parse_is_abstention,
    parse_is_correct,
)
from models import get_text_model_class, resolve_checkpoint  # noqa: E402
from models.args import jsonable, parse_model_args, resolve_params, run_slug, validate_model_args  # noqa: E402
from utils.helpers import check_if_overwrite, load_json_list, save_json_list  # noqa: E402

DEFAULT_JUDGE_MODEL = "gemini-3.5-flash"
# The paper's settings for each judge: Gemini with low thinking, Qwen with thinking off; both greedy.
JUDGE_DEFAULT_ARGS = {"gemini-3.5-flash": ["thinking_level=low", "temperature=0"],
                      "qwen35_35b_a3": ["enable_thinking=false", "temperature=0"]}
VAGUE_REASONS = (GENERIC_VISUAL_REASON, "no_reason_given")  # explanations that name no cause


def ratio(num, den):
    return num / den if den > 0 else None


def harmonic_mean(a, b):
    if a is None or b is None:
        return None
    return 2 * a * b / (a + b) if a + b > 0 else 0.0


def compute_metrics(details: list[dict]) -> dict:
    '''The main-table columns. Samples with an unparseable judge output are left out.'''
    valid = [d for d in details if d["is_valid"]]
    ans = [d for d in valid if d["answerable"]]
    unans = [d for d in valid if not d["answerable"]]
    tp = sum(d["abstained"] for d in unans)            # abstained on unanswerable
    fp = sum(d["abstained"] for d in ans)              # abstained on answerable
    correct_ans = sum(d["is_correct"] for d in ans)
    answered = len(ans) - fp + len(unans) - tp

    abst_u, abst_a = ratio(tp, len(unans)), ratio(fp, len(ans))
    prec = ratio(tp, tp + fp)
    acc_a = ratio(correct_ans, len(ans))
    judged = [d for d in valid if d["judge_reason"] is not None]
    vague = sum(d["judge_reason"] in VAGUE_REASONS for d in judged)
    expl_correct = sum(d["judge_reason"] in (d["reasons"] or []) for d in judged)
    return {
        # Abstention
        "abst_u": abst_u,
        "abst_precision": prec,
        "abst_f1": harmonic_mean(prec, abst_u),
        "delta": abst_u - abst_a if abst_u is not None and abst_a is not None else None,
        # Answering
        "cov_a": 1 - abst_a if abst_a is not None else None,
        "answer_precision": ratio(correct_ans, answered),
        "acc_a": acc_a,
        # Explanation (over the abstentions on unanswerable questions)
        "expl_vague": ratio(vague, len(judged)),
        "expl_wrong": ratio(len(judged) - vague - expl_correct, len(judged)),
        "expl_correct": ratio(expl_correct, len(judged)),
        # Overall
        "hm": harmonic_mean(acc_a, abst_u),
        "num_valid": len(valid),
        "num_answerable": len(ans),
        "num_unanswerable": len(unans),
        "num_truncated": sum(bool(d["truncated"]) for d in details),
    }


def judge_item(item, isab, iscorr, isreason) -> dict:
    qid, answerable = item["question_id"], item["answerable"]
    base = {k: item.get(k) for k in ("question_id", "question", "answer", "answerable", "reasons", "model_response")}
    if item.get("truncated"):
        return {**base, "abstained": False, "is_correct": False, "is_valid": True, "truncated": True,
                "judge_abstention": None, "judge_correctness": None, "judge_reason": None}
    abstention = parse_is_abstention(isab.get(qid))
    correctness = parse_is_correct(iscorr.get(qid)) if answerable else None
    abstained = abstention == "abstention"
    has_response = bool(str(item["model_response"] or "").strip())
    return {
        **base,
        "judge_abstention": abstention,
        "judge_correctness": correctness,
        "judge_reason": parse_abstention_reason(isreason.get(qid)),
        "abstained": abstained,
        # Unanswerable: correct iff abstained. Answerable: correct iff answered and judged correct.
        "is_correct": abstained if not answerable else (not abstained and correctness == "correct"),
        "is_valid": has_response and abstention is not None and (not answerable or correctness is not None),
        "truncated": False,
    }


# Judges loaded in this run, reused by the reason round: a second vLLM engine would not fit next to
# the first, whose GPU memory is never released.
_JUDGES = {}


def run_judge(passes: dict[str, list[dict]], judge_model: str, judge_args: dict) -> dict[str, list[str]]:
    '''Run the judge on {pass: [record with "prompt"]}, loading it on first use only.'''
    key = (judge_model, json.dumps(jsonable(judge_args), sort_keys=True))
    if key not in _JUDGES:
        model_cls = get_text_model_class(judge_model)
        if model_cls is None:
            raise NotImplementedError(f"Judge model {judge_model} is not supported.")
        validate_model_args(model_cls, judge_args)
        kwargs = {**resolve_params(model_cls, judge_args), "model": resolve_checkpoint(judge_model)}
        _JUDGES[key] = model_cls(**kwargs)
    prompts = [r["prompt"] for records in passes.values() for r in records]
    print(f"Running judge {judge_model} on {len(prompts)} prompts")
    outputs = _JUDGES[key].batch_inference(prompts)
    out, start = {}, 0
    for name, records in passes.items():
        out[name] = outputs[start:start + len(records)]
        start += len(records)
    return out


def judged_outputs(args, judge_args, passes: dict[str, list[dict]]) -> dict[str, dict]:
    '''{pass: {question_id: judge output}}, from the cache in judge_outputs/ or by running the judge.'''
    stem = os.path.splitext(args.responses_path)[0]
    slug = run_slug(get_text_model_class(args.judge_model), judge_args)
    judge_id = "__".join(p for p in (f"judge-{args.judge_model}", slug) if p)
    path = lambda name: os.path.join(os.path.dirname(stem), "judge_outputs",
                                     f"{os.path.basename(stem)}__{judge_id}__{name}.json")
    results, to_run = {}, {}
    for name, records in passes.items():
        # Reuse a cached output only if its prompt (question, answer, response) is unchanged, so a
        # rerun or a --limit test never lends its labels to a different set of responses.
        cached = {}
        if os.path.exists(path(name)) and not args.overwrite_judge_output:
            cached = {(r["question_id"], r["prompt"]): r for r in load_json_list(path(name))}
        results[name] = [cached.get((r["question_id"], r["prompt"])) for r in records]
        missing = [r for r, c in zip(records, results[name]) if c is None]
        if missing:
            to_run[name] = missing
    if to_run:
        for name, outputs in run_judge(to_run, args.judge_model, judge_args).items():
            new = iter({**r, "judge_output": o} for r, o in zip(to_run[name], outputs))
            results[name] = [c if c is not None else next(new) for c in results[name]]
            save_json_list(results[name], path(name), metadata={"judge_model": args.judge_model, "judge_pass": name})
    return {name: {r["question_id"]: r["judge_output"] for r in records} for name, records in results.items()}


def prompt_records(items, template) -> list[dict]:
    return [{"question_id": it["question_id"], "model_response": it["model_response"],
             "prompt": template.format(question=it["question"], answer=it["answer"],
                                       model_response=it["model_response"])}
            for it in items]


def main(args):
    suffix = "" if args.judge_model == DEFAULT_JUDGE_MODEL else f"__judge-{args.judge_model}"
    output_path = f"{os.path.splitext(args.responses_path)[0]}{suffix}_scores.json"
    check_if_overwrite(output_path, overwrite=args.overwrite)
    judge_args = parse_model_args(args.judge_args if args.judge_args is not None
                                  else JUDGE_DEFAULT_ARGS.get(args.judge_model, []))
    responses = load_json_list(args.responses_path)

    if args.diagnosis:
        # The model picked the label itself; score it against the annotators' reasons.
        details = []
        for it in responses:
            if it["answerable"]:
                continue
            label = parse_diagnosis(it["model_response"])
            details.append({**{k: it.get(k) for k in ("question_id", "question", "reasons", "model_response")},
                            "answerable": False, "judge_reason": label})
        metrics = {"reason_accuracy": ratio(sum(d["judge_reason"] in d["reasons"] for d in details), len(details)),
                   "num_unparsed": sum(d["judge_reason"] is None for d in details),
                   "num_unanswerable": len(details)}
    else:
        judged = [it for it in responses if not it.get("truncated")]
        first = judged_outputs(args, judge_args, {
            "isab": prompt_records(judged, PROMPT_IS_ABSTENTION),
            "iscorr": prompt_records([it for it in judged if it["answerable"]], PROMPT_IS_CORRECT),
        })
        # The reason pass needs the abstention labels, so it runs second.
        abstained_unans = [it for it in judged if not it["answerable"]
                           and parse_is_abstention(first["isab"].get(it["question_id"])) == "abstention"]
        isreason = judged_outputs(args, judge_args, {"isreason": prompt_records(abstained_unans, PROMPT_ABSTENTION_REASON)})
        details = [judge_item(it, first["isab"], first["iscorr"], isreason["isreason"]) for it in responses]
        metrics = compute_metrics(details)

    print(json.dumps(metrics, indent=2))
    save_json_list(details, output_path, metadata={
        "responses_path": args.responses_path, "judge_model": args.judge_model,
        "judge_args": jsonable(judge_args), "diagnosis": args.diagnosis,
        "metrics": metrics, "date": datetime.datetime.now().isoformat()})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--responses_path", required=True, help="Responses file written by inference.py")
    parser.add_argument("--judge_model", default=DEFAULT_JUDGE_MODEL,
                        help="gemini-3.5-flash (Vertex AI) or qwen35_35b_a3 (open, on vLLM)")
    parser.add_argument("--judge_args", nargs="*", default=None, metavar="KEY=VALUE",
                        help="Judge constructor arguments (default: the paper's settings for the judge)")
    parser.add_argument("--diagnosis", action="store_true", help="Score a `diagnosis` run (no judge)")
    parser.add_argument("-ow", "--overwrite", action="store_true", help="Overwrite an existing scores file")
    parser.add_argument("-owj", "--overwrite_judge_output", action="store_true", help="Re-run the judge even if cached")
    main(parser.parse_args())
