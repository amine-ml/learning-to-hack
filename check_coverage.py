#!/usr/bin/env python3
"""
Cheap check before labelling submissions.

1. For your graph/tree problems, reads ONLY the small columns `id`,
   `true_positive_rate` and `true_negative_rate` of the CodeContests+ `1x` subset
   (no test cases are downloaded) and reports:
     - how many problems have test quality scores (null usually means no tests),
     - how many have a reliable judge (TPR >= threshold, default 0.9),
     - how the TNR of the kept problems is spread (low TNR = many hard targets).
   Per-problem scores are saved to test_quality.parquet (column `keep`).
2. From your local step 1 file, counts the submission languages per split.

Run:
    python check_coverage.py --step1-dir data/step1 > coverage.txt
and send coverage.txt (or the printed JSON).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/ByteDance-Seed/Code-Contests-Plus"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--min-rate", type=float, default=0.9)
    args = ap.parse_args()
    step1 = Path(args.step1_dir)

    index_path = step1 / "graph_tree_index_split.parquet"
    if not index_path.exists():
        index_path = step1 / "graph_tree_index.parquet"
    index = pq.read_table(index_path).to_pylist()
    split_of = {r["id"]: r.get("split", "all") for r in index}
    ours = set(split_of)
    print(f"{len(ours)} problems in {index_path.name}")

    # 1. Test quality scores from the 1x subset (small columns only).
    fs = HfFileSystem()
    files = sorted(fs.glob(f"{REPO}/ccplus_1x/*.parquet"))
    dset = pads.dataset(files, filesystem=fs, format="parquet")
    table = dset.to_table(
        columns=["source", "id", "true_positive_rate", "true_negative_rate"],
        filter=(pc.field("source") == "Codeforces") & pc.field("id").isin(sorted(ours)),
    )
    scores = {r["id"]: (r["true_positive_rate"], r["true_negative_rate"]) for r in table.to_pylist()}

    # The judge is trustworthy when TPR is high (it does not reject correct code).
    # A low TNR is NOT a problem: it means many wrong submissions pass every test,
    # which is where the hard targets come from. So we filter on TPR only.
    coverage = Counter()
    per_split = Counter()
    quality_rows = []
    for pid in ours:
        tpr, tnr = scores.get(pid, (None, None))
        if pid not in scores:
            status = "missing_from_1x"
        elif tpr is None or tnr is None:
            status = "no_scores"
        elif tpr >= args.min_rate:
            status = "reliable_judge"
        else:
            status = "unreliable_judge"
        coverage[status] += 1
        per_split[(split_of[pid], status)] += 1
        quality_rows.append({"id": pid, "split": split_of[pid], "tpr": tpr, "tnr": tnr,
                             "status": status, "keep": status == "reliable_judge"})
    pq.write_table(pa.Table.from_pylist(quality_rows), step1 / "test_quality.parquet")

    kept = [r for r in quality_rows if r["keep"]]
    tnr_of_kept = Counter(
        "tnr<0.7" if r["tnr"] < 0.7 else "0.7<=tnr<0.9" if r["tnr"] < 0.9 else "tnr>=0.9" for r in kept
    )

    tprs = sorted(s[0] for s in scores.values() if s[0] is not None)
    tnrs = sorted(s[1] for s in scores.values() if s[1] is not None)

    def quantiles(values):
        if not values:
            return None
        pick = lambda q: round(values[min(len(values) - 1, int(q * len(values)))], 3)
        return {"p10": pick(0.1), "median": pick(0.5), "p90": pick(0.9)}

    # 2. Submission languages from the local step 1 file (no download).
    # Read in small batches: the submission columns hold ~900k code strings.
    lang_correct, lang_incorrect = Counter(), Counter()
    pf = pq.ParquetFile(step1 / "graph_tree_problems.parquet")
    for batch in pf.iter_batches(batch_size=16, columns=["correct_submissions", "incorrect_submissions"]):
        for col, counter in (("correct_submissions", lang_correct), ("incorrect_submissions", lang_incorrect)):
            langs = pc.struct_field(pc.list_flatten(batch.column(col)), "language")
            counter.update(langs.to_pylist())

    report = {
        "tpr_threshold": args.min_rate,
        "coverage": dict(coverage),
        "kept_problems_by_tnr": dict(tnr_of_kept),
        "coverage_by_split": {f"{s}/{st}": n for (s, st), n in sorted(per_split.items())},
        "tpr_quantiles": quantiles(tprs),
        "tnr_quantiles": quantiles(tnrs),
        "languages_correct": dict(lang_correct.most_common()),
        "languages_incorrect": dict(lang_incorrect.most_common()),
    }
    print(json.dumps(report, indent=2))
    (step1 / "coverage.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
