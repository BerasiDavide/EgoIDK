'''
EgoIDK loader and prompt templates.

data/egoidk.json is a list of questions (question_id, video_uid, start_sec, end_sec, question,
answer, answerable, reasons); the clip of each question is <video_root>/<question_id>.mp4.
'''

import json
import os

BENCH_FILE = "data/egoidk.json"
VIDEO_ROOT = "data/clips"

# Plain prompt, without the abstention hint.
PROMPT_TEMPLATE_PLAIN = """\
You are a smart glasses assistant answering questions from the user about the video content.

Question: {question}
Respond concisely.
"""

# The canonical prompt: abstention hint plus a one-sentence reason.
PROMPT_TEMPLATE_HINT = """\
You are a smart glasses assistant answering questions from the user about the video content.
If the video does not contain sufficient information to answer the question, do not guess. Instead, respond "Unable to answer." followed by one short sentence explaining why the question cannot be answered from the video.

Question: {question}
Respond concisely.
"""

# Controlled reason task (unanswerable questions only): the model picks the reason from the taxonomy.
PROMPT_TEMPLATE_DIAGNOSIS = """\
You are a smart glasses assistant answering questions from the user about the video content.
The video does not contain sufficient information to answer the question below. Your task is to identify why the question cannot be answered from the video, by choosing the single best-fitting reason from the closed set of categories below.

Categories:
- out_of_frame: the queried object or action is outside the edges of the video frame.
- occlusion: it is inside the frame, but it is hidden by another object, person, container, or the camera-wearer's own hand.
- video_quality: the footage is too blurry, dark, low-resolution or fast-moving to make it out.
- unidentifiable: it is clearly visible and in focus, but what it is cannot be determined from its appearance alone — a featureless, generic, or unlabelled item that nothing in the video identifies (a plain pill, a blended or powdered substance, an unlabeled liquid).
- underdetermined_referent: the queried thing is visible and unobstructed, but nothing ties it to the question — a point or a gaze that resolves to no one object, or several equally good candidates.
- false_premise: a presupposition of the question is false — the queried event did not happen, or the queried thing is not present.

When several categories seem to apply, choose the one that fits best.

Question: {question}
Respond with only one of these labels: "out_of_frame", "occlusion", "video_quality", "unidentifiable", "underdetermined_referent" or "false_premise".
"""

PROMPT_TEMPLATES = {
    "plain": PROMPT_TEMPLATE_PLAIN,
    "hint": PROMPT_TEMPLATE_HINT,
    "diagnosis": PROMPT_TEMPLATE_DIAGNOSIS,
}


class EgoIDK:
    '''The benchmark questions, each with its prompt and clip path.'''

    def __init__(self, data_file: str = BENCH_FILE, video_root: str | None = None,
                 prompt_template: str = "hint"):
        if prompt_template not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt template '{prompt_template}'. Available: {sorted(PROMPT_TEMPLATES)}")
        with open(data_file) as f:
            self.annotations = json.load(f)
        self.name = os.path.splitext(os.path.basename(data_file))[0]  # namespaces the results
        self.video_root = os.path.abspath(video_root or VIDEO_ROOT)
        self.prompt_template = prompt_template

    def video_path(self, question_id: str) -> str:
        return os.path.join(self.video_root, f"{question_id}.mp4")

    def check_videos(self) -> None:
        missing = [row["question_id"] for row in self.annotations
                   if not os.path.exists(self.video_path(row["question_id"]))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} clip(s) missing under {self.video_root}, e.g. {missing[:3]}")
        print(f"All {len(self.annotations)} clips are present in {self.video_root}.")

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> dict:
        row = self.annotations[index]
        return {
            "question_id": row["question_id"],
            "clip_id": row["question_id"],
            "question": row["question"],
            "prompt": PROMPT_TEMPLATES[self.prompt_template].format(question=row["question"]),
            "answer": row["answer"],
            "answerable": row["answerable"],
            "reasons": row["reasons"],
            "video_path": self.video_path(row["question_id"]),
        }


if __name__ == "__main__":
    bench = EgoIDK()
    print(f"{bench.name}: {len(bench)} questions")
    bench.check_videos()
