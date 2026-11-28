"""Combine raw outputs and manual scores into the evaluation record and per-model means.
Run from this folder:  python score_summary.py   (writes lab_outputs/eval_summary.md)
"""
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def summarize_scores(outputs_path, scores_path, eval_out_path=None):
    """Build markdown evaluation summary from raw outputs and manual scores."""
    with open(outputs_path, encoding="utf-8") as f:
        outputs = {r["topic"]: r for r in json.load(f)}
    with open(scores_path, encoding="utf-8") as f:
        scores = json.load(f)

    if set(outputs) != set(scores):
        raise ValueError("Topic mismatch between outputs and scores.")

    lines = [
        "| Topic | Model | Relevance | Readability | Usefulness | Total /6 | Notes |",
        "|---|---|---|---|---|---|---|",
    ]
    tot = {"base": [], "adapted": []}
    crit = {"base": [[], [], []], "adapted": [[], [], []]}
    for topic in outputs:
        for model in ("base", "adapted"):
            r, d, u, note = scores[topic][model]
            tot[model].append(r + d + u)
            for i, v in enumerate((r, d, u)):
                crit[model][i].append(v)
            lines.append(f"| {topic} | {model.capitalize()} | {r} | {d} | {u} | {r + d + u} | {note} |")

    lines += [
        "",
        "| Model | Mean relevance | Mean readability | Mean usefulness | Mean total /6 |",
        "|---|---|---|---|---|",
    ]
    for model in ("base", "adapted"):
        means = [sum(c) / len(c) for c in crit[model]]
        lines.append(
            f"| {model.capitalize()} | {means[0]:.2f} | {means[1]:.2f} | {means[2]:.2f} "
            f"| {sum(tot[model]) / len(tot[model]):.2f} |"
        )
    wins = sum(a > b for a, b in zip(tot["adapted"], tot["base"]))
    ties = sum(a == b for a, b in zip(tot["adapted"], tot["base"]))
    lines.append(
        f"\nAdapted scored higher on {wins} topics, tied on {ties}, lower on {len(outputs) - wins - ties}."
    )
    text = "\n".join(lines)
    if eval_out_path is not None:
        Path(eval_out_path).write_text(text, encoding="utf-8")
    return text


def main():
    text = summarize_scores(
        BASE_DIR / "lab_outputs" / "outputs.json",
        BASE_DIR / "data" / "scores.json",
        BASE_DIR / "lab_outputs" / "eval_summary.md",
    )
    print(text)


if __name__ == "__main__":
    main()
