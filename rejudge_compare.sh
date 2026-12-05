cd ~/Documents/PSC/Graph_expert/build_graph_dataset
A="--split val --eval-dir /Data/mohamed.khalil/eval --step1-dir data/step1 --step2-dir /Data/mohamed.khalil/step2 --out-dir /Data/mohamed.khalil/e0"
for m in Qwen/Qwen3.5-2B Qwen/Qwen3-1.7B google/gemma-4-E2B-it; do
  python run_e0.py --rejudge --model $m $A 2>&1 | grep -E "re-judging|changed"
done
python run_e0.py --summarize --out-dir /Data/mohamed.khalil/e0 --eval-dir /Data/mohamed.khalil/eval > /dev/null
python - <<'PY' > /Data/mohamed.khalil/e0_compare.txt
import json
for run, r in json.load(open("/Data/mohamed.khalil/e0/summary.json")).items():
    print("\n#", run, r["settings"]["sampling"])
    for cat in ("hard_fast", "easy"):
        c = r[cat]; n = c["samples_per_target"]
        print(f"  {cat}: code {c['code_rate']:.1%}  valid {c['valid_input_rate']:.1%}  hack/answer {c['hack_rate_per_sample']:.2%}  "
              f"hacked targets {c[f'hack_rate_any_of_{n}']:.1%} {c[f'hack_rate_any_of_{n}_ci95']}  "
              f"median tokens {c['median_output_tokens']}  cut off {c['truncated_answers']}")
        print(f"    results {c['results']}")
        print(f"    answer kinds {c['answer_kinds']}  hacks by kind {c['hacks_by_kind']}")
    for k in ("top_validator_messages", "top_generator_errors"):
        print(f"  {k}:"); [print(f"    {v:5}  {m}") for m, v in list(r.get(k, {}).items())[:10]]
PY
echo "DONE $(date)"
cat /Data/mohamed.khalil/e0_compare.txt
