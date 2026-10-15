# -*- coding: utf-8 -*-
"""Run the full text-to-gloss evaluation and write results to CSV.

    python -m eval.run_gloss_eval --split all
    python -m eval.run_gloss_eval --split heldout

Produces three tables in outputs/:
    gloss_eval_overall.csv       headline metrics
    gloss_eval_by_construction.csv  where the system fails, by sentence type
    gloss_eval_ablation.csv      each rule disabled in turn
    gloss_eval_predictions.csv   every sentence with gold and predicted gloss

The ablation table is what turns this from a demo into a research result: it
shows each grammar rule's individual contribution, which is exactly the evidence
an examiner asks for when you claim a rule is necessary.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text2gloss.translate import Translator, ALL_RULE_NAMES  # noqa: E402
from text2gloss.lexicon import Lexicon  # noqa: E402
from eval import gloss_metrics as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "dataset", "reference_sentences.csv")
OUT = os.path.join(ROOT, "outputs")


def load_rows(split="all"):
    rows = []
    with open(REF, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split == "all" or r["split"] == split:
                rows.append(r)
    return rows


def predict(rows, disabled=None):
    tr = Translator(disabled_rules=disabled)
    refs, hyps, details = [], [], []
    for r in rows:
        gold = r["gloss"].split()
        toks, ctx = tr.translate(r["urdu"])
        pred = [t.gloss_id for t in toks]
        refs.append(gold)
        hyps.append(pred)
        fs = sum(1 for t in toks if t.is_fingerspelled)
        details.append({
            "id": r["id"], "urdu": r["urdu"], "english": r["english"],
            "construction": r["construction"], "split": r["split"],
            "gold": " ".join(gold), "pred": " ".join(pred),
            "correct": int(gold == pred),
            "fingerspelled_tokens": fs,
            "rules_fired": "|".join(sorted(set(ctx.fired))),
        })
    return refs, hyps, details


def coverage(details):
    """Share of predicted tokens that came from the lexicon, not fingerspelling."""
    tot = sum(len(d["pred"].split()) for d in details)
    fs = sum(d["fingerspelled_tokens"] for d in details)
    return 1 - (fs / tot) if tot else 0.0


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all",
                    choices=["all", "train", "heldout"])
    args = ap.parse_args()

    rows = load_rows(args.split)
    refs, hyps, details = predict(rows)
    overall = M.summarise(refs, hyps)
    overall["split"] = args.split
    overall["lexicon_coverage"] = round(coverage(details), 4)
    overall["lexicon_size"] = len(Lexicon())

    # --- per construction ---
    by = defaultdict(lambda: ([], []))
    for r, h, d in zip(refs, hyps, details):
        by[d["construction"]][0].append(r)
        by[d["construction"]][1].append(h)
    by_rows = []
    for cons, (rr, hh) in sorted(by.items()):
        s = M.summarise(rr, hh)
        s["construction"] = cons
        by_rows.append(s)

    # --- ablation: disable one rule at a time ---
    abl_rows = []
    base = overall["exact_match"]
    for rule in ALL_RULE_NAMES:
        r2, h2, _ = predict(rows, disabled={rule})
        s = M.summarise(r2, h2)
        s["disabled_rule"] = rule
        s["delta_exact_match"] = round(s["exact_match"] - base, 4)
        abl_rows.append(s)

    write_csv(os.path.join(OUT, "gloss_eval_overall.csv"),
              [overall], list(overall.keys()))
    write_csv(os.path.join(OUT, "gloss_eval_by_construction.csv"),
              by_rows, ["construction"] + [k for k in by_rows[0] if k != "construction"])
    write_csv(os.path.join(OUT, "gloss_eval_ablation.csv"),
              abl_rows, ["disabled_rule", "delta_exact_match"] +
              [k for k in abl_rows[0] if k not in ("disabled_rule", "delta_exact_match")])
    write_csv(os.path.join(OUT, "gloss_eval_predictions.csv"), details,
              list(details[0].keys()))

    # --- console report ---
    print(f"\n=== TEXT-TO-GLOSS EVALUATION  (split={args.split}, n={len(rows)}) ===")
    for k in ("exact_match", "wer", "bleu1", "bleu2", "bleu4",
              "precision", "recall", "f1", "lexicon_coverage"):
        print(f"  {k:<20} {overall[k]:.4f}")
    print(f"  {'substitutions':<20} {overall['substitutions']}")
    print(f"  {'insertions':<20} {overall['insertions']}")
    print(f"  {'deletions':<20} {overall['deletions']}")

    print("\n--- by construction ---")
    print(f"  {'construction':<14}{'n':>4}{'exact':>8}{'WER':>8}{'F1':>8}")
    for s in by_rows:
        print(f"  {s['construction']:<14}{s['sentences']:>4}"
              f"{s['exact_match']:>8.2f}{s['wer']:>8.2f}{s['f1']:>8.2f}")

    print("\n--- ablation (exact-match drop when rule removed) ---")
    for s in sorted(abl_rows, key=lambda x: x["delta_exact_match"]):
        print(f"  {s['disabled_rule']:<28}{s['delta_exact_match']:>+8.3f}"
              f"   WER {s['wer']:.3f}")

    print(f"\nwrote 4 CSVs to {OUT}/")


if __name__ == "__main__":
    main()
