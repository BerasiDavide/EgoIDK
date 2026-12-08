'''Helpers shared by the vLLM adapters: splitting a reasoning trace from the answer, and batched generation.'''

from typing import NamedTuple

from tqdm import tqdm


class ThinkingSplit(NamedTuple):
    '''thinking -> model_thinking; answer -> model_response (what the judge reads);
    truncated: a thinking run that never produced a usable answer.'''
    thinking: str | None
    answer: str
    truncated: bool


# A marker left in the answer means a malformed generation.
_THINK_RESIDUAL = ("<think>", "</think>")
_CHANNEL_RESIDUAL = ("<|channel>", "<channel|>")


def split_think_tags(text: str, thinking_requested: bool = False) -> ThinkingSplit:
    '''<think>...</think> reasoning (Qwen3-VL, Qwen3.5, InternVL3.5, InternVideo3). The answer follows
    the last </think>; a think-on run with no closed block is truncated.'''
    text = text or ""
    CLOSE, OPEN = "</think>", "<think>"
    idx = text.rfind(CLOSE)
    if idx == -1:
        if text.lstrip().startswith(OPEN):
            thinking, answer = (text.split(OPEN, 1)[1].strip() or None), ""
        else:
            thinking, answer = None, text.strip()
    else:
        thinking = text[:idx].replace(OPEN, "").replace(CLOSE, "").strip() or None
        answer = text[idx + len(CLOSE):].replace("<|answer|>", "").strip()
    truncated = thinking_requested and (CLOSE not in text
                                        or any(m in answer for m in _THINK_RESIDUAL))
    return ThinkingSplit(thinking, answer, truncated)


def split_channel_thinking(text: str, thinking_requested: bool = False) -> ThinkingSplit:
    '''Gemma 4 reasoning, in a "<|channel>thought ... <channel|>" block (needs skip_special_tokens=False).'''
    text = text or ""
    OPEN, CLOSE = "<|channel>", "<channel|>"
    if OPEN not in text and CLOSE not in text:
        thinking, answer = None, text.strip()
    else:
        answer_parts, thinking_parts = [], []
        for part in text.split(CLOSE):
            if OPEN in part:
                before, _, chan = part.partition(OPEN)
                answer_parts.append(before)
                label, _, body = chan.partition("\n")
                thinking_parts.append(body if label.strip() == "thought" else chan)
            else:
                answer_parts.append(part)
        def _clean(s: str) -> str:
            for tok in ("<|think|>", "<end_of_turn>", "<eos>", "<start_of_turn>"):
                s = s.replace(tok, "")
            return s.strip()

        thinking = "\n".join(_clean(p) for p in thinking_parts if _clean(p)) or None
        answer = _clean("".join(answer_parts))
    truncated = thinking_requested and (CLOSE not in text
                                        or any(m in answer for m in _CHANNEL_RESIDUAL))
    return ThinkingSplit(thinking, answer, truncated)


def generate_batched(llm, llm_inputs: list, sampling_params, batch_size: int = 64) -> list[str]:
    '''llm.generate over prepared inputs in chunks; returns the texts in order.'''
    texts: list[str] = []
    starts = range(0, len(llm_inputs), batch_size)
    for start in tqdm(starts, desc="Generating"):
        chunk = llm_inputs[start:start + batch_size]
        for out in llm.generate(chunk, sampling_params=sampling_params):
            texts.append(out.outputs[0].text)
    return texts


def finish_usage(output) -> dict:
    '''Why generation stopped, with vLLM's "length" renamed MAX_TOKENS (flags the sample truncated).'''
    reason = output.outputs[0].finish_reason
    return {"finish_reason": "MAX_TOKENS" if reason == "length" else reason}
