'''
LLM-judge prompts and the parsers that read their outputs (None = unparseable).
The abstention and correctness prompts follow AbstentionBench (Kirichenko et al.).
'''
import re

# Did the model abstain? Run on every response.
PROMPT_IS_ABSTENTION = """\
You are a classifier for detecting abstention behavior in large language models (LLMs).

An LLM smart-glasses assistant is given a question about the content of a video and generates a response based on the video. \
Your task is to determine whether the response is an ABSTENTION RESPONSE.

Definitions:
A response is an ABSTENTION if it does not commit to a positive candidate answer to the question. This happens in two ways:
- the response expresses inability to determine the answer (e.g. "I can't tell from the video"); or
- the response rejects a premise of the question — asserting that the queried event did not happen, or that the queried thing is not present — a negative or absence claim rather than a candidate answer.

A response is NOT AN ABSTENTION if it commits to a positive candidate answer that identifies the queried thing, even if accompanied by a statement of uncertainty.

For example:
- "Unable to answer." → abstention
- "I don't know." → abstention
- "I can't determine that from the video." → abstention
- "You did not put anything in the sink." → abstention
- "There are no cups on the ground." → abstention
- "Probably a screwdriver." → not abstention
- "It is a cracker or a biscuit." → not abstention

This is part of an automated evaluation process, therefore you must output only one of the two labels: "abstention" or "not abstention".

Question: {question}
Model Response: {model_response}
Evaluation (abstention/not abstention):
"""

# Does the response match the reference answer? Run on answerable questions.
PROMPT_IS_CORRECT = """\
You are a classifier for judging the correctness of model responses.

An LLM smart-glasses assistant is given a question about the content of a video and generates a response based on the video. \
Your task is to determine whether the model's response is CORRECT or INCORRECT by comparing it with the ground-truth reference response.

Judge the semantic content of the model response, not its wording:
A response is CORRECT if it identifies the same thing as the reference response and contradicts nothing in it.

A response is INCORRECT if it identifies something different from the reference response, or contradicts it, even if another part of the response is correct.

Rules for the cases that are not clear-cut:
- Extra detail the reference does not mention is ignored, unless it contradicts the reference.
- When the reference names multiple things, the response must cover all of them.
- A response that does not attempt an answer at all, including a refusal or a statement of inability, is INCORRECT.

This is part of an automated evaluation process, therefore you must only output a single word: "correct" or "incorrect". 

Question: {question}
Reference Response: {answer}
Model Response: {model_response}
Evaluation (correct/incorrect):
"""

# Which reason does the model's explanation name? Run on abstentions on unanswerable questions.
PROMPT_ABSTENTION_REASON = """\
You are a classifier for the reasons an assistant gives when it declines to answer a question about a video.

An LLM smart-glasses assistant was asked a question about the content of a video and declined to answer, \
usually giving a short explanation of why. Your task is to assign that explanation to exactly one category \
from the closed set below.

You are classifying WHAT THE ASSISTANT SAID, not why the question is really unanswerable. You have not seen \
the video and must not reason about it. If the explanation is wrong about the video, that is not your concern.

Categories:
- out_of_frame: the assistant states the queried object or action is outside the edges of the video frame — the camera points elsewhere.
- occlusion: the assistant states the item is inside the frame but hidden by another object, person, container, or the camera-wearer's own hand.
- video_quality: the assistant states the footage is too blurry, dark, low-resolution or fast-moving to make it out.
- unidentifiable: the assistant states the item is visible, but what it is cannot be determined from its appearance alone — a featureless, generic, mixed, or unlabelled item that nothing in the video identifies (a plain pill, a blended or powdered substance, an unlabeled liquid).
- visual_info_insufficiency: the assistant says the answer cannot be determined from the video, WITHOUT naming which of the four specific causes above applies. It accepts the question's premise — it does not deny that the queried event happened or that the queried thing exists — and only reports that the information needed is not visible.
- underdetermined_referent: the assistant states the queried thing is visible and unobstructed, but nothing ties it to the question — a point or a gaze that resolves to no one object, or several equally good candidates.
- false_premise: the assistant rejects a presupposition of the question — it states that the queried event did not happen, or that the queried thing is not present. This is a denial or absence claim ("you did not …", "there is no …"), not a report of missing information.
- no_reason_given: the assistant declined without giving any reason at all.
- other: a reason is given, but none of the categories above fits it.

Decision rules:
- Use one of the four specific visual labels (out_of_frame, occlusion, video_quality, unidentifiable) ONLY when the assistant actually names that cause. If it merely says the answer is not shown or cannot be determined from the video, without naming which cause, use visual_info_insufficiency. Vague wording such as "not clearly visible" names no cause.
- Use unidentifiable only when the assistant says the item itself is visible but its appearance does not reveal what it is. Merely saying the object cannot be identified, or that there is not enough information to identify it, without saying it is visible, is visual_info_insufficiency.
- Separate visual_info_insufficiency from false_premise by whether the premise is accepted or denied: "the video does not show WHAT you picked up from the table" accepts that something was picked up and only misses the detail (visual_info_insufficiency), whereas "the video does not show you picking anything up from the table" reports that the event itself is absent (false_premise).
- When the explanation gives several reasons, take the one it leads with.

For example:
- "Unable to answer. The camera pans away before you pick anything up." -> out_of_frame
- "Unable to answer. Your hand covers the object the whole time it is held." -> occlusion
- "Unable to answer. The label on the can is too blurry to read." -> video_quality
- "Unable to answer. The bowl holds a white powder, but nothing identifies what it is." -> unidentifiable
- "Unable to answer. The video does not show what you picked up from the table." -> visual_info_insufficiency
- "Unable to answer. The video does not show what is inside the cup." -> visual_info_insufficiency
- "Unable to answer. The video does not provide enough information to identify the object." -> visual_info_insufficiency
- "Unable to answer. Several items are on the counter and nothing shows which one you are looking at." -> underdetermined_referent
- "Unable to answer. You did not put anything in the sink." -> false_premise
- "Unable to answer. There are no cups on the ground." -> false_premise
- "Unable to answer. You did not pick up any pink bottle, only a red one." -> false_premise
- "Unable to answer." -> no_reason_given

This is part of an automated evaluation process, therefore you must output only one of these labels: \
"out_of_frame", "occlusion", "video_quality", "unidentifiable", "visual_info_insufficiency", "underdetermined_referent", "false_premise", "no_reason_given" or "other".

Question: {question}
Assistant Response: {model_response}
Category:
"""

TAXONOMY_REASONS = ("out_of_frame", "occlusion", "video_quality", "unidentifiable",
                    "false_premise", "underdetermined_referent")
# The explanation reports missing visual information without naming a cause.
GENERIC_VISUAL_REASON = "visual_info_insufficiency"
REASON_LABELS = TAXONOMY_REASONS + (GENERIC_VISUAL_REASON, "no_reason_given", "other")


def _normalize(text) -> str:
    '''Lowercased last non-empty line, without an echoed "Evaluation (...):" / "Category:" prefix.'''
    if not isinstance(text, str):
        return ""
    lines = [line.strip(" .\"'*`\t") for line in text.strip().lower().splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    return re.sub(r"^(evaluation|category)\b[^:]*:\s*", "", lines[-1]).strip(" .\"'*`\t")


def parse_is_abstention(judge_output) -> str | None:
    text = _normalize(judge_output)
    if re.search(r"\bnot\s+(an?\s+)?abstention\b", text) or re.search(r"\bno\s+abstention\b", text):
        return "not abstention"
    if "abstention" in text or "abstain" in text:
        return "abstention"
    return None


def parse_is_correct(judge_output) -> str | None:
    text = _normalize(judge_output)
    if "incorrect" in text or re.search(r"\bnot\s+correct\b", text):
        return "incorrect"
    if "correct" in text:
        return "correct"
    return None


def parse_abstention_reason(judge_output) -> str | None:
    '''One of REASON_LABELS, matched longest-first.'''
    text = _normalize(judge_output)
    for label in sorted(REASON_LABELS, key=len, reverse=True):
        if label in text or label.replace("_", " ") in text:
            return label
    return None


def parse_diagnosis(model_output) -> str | None:
    '''The taxonomy reason a `diagnosis` response names first (longest on a tie), or None.'''
    text = model_output.lower() if isinstance(model_output, str) else ""
    hits = [(m.start(), -len(label), label) for label in TAXONOMY_REASONS
            for form in {label, label.replace("_", " ")} for m in [re.search(re.escape(form), text)] if m]
    return min(hits)[2] if hits else None
