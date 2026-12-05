cd ~/Documents/PSC/Graph_expert/build_graph_dataset
D=/Data/mohamed.khalil
for m in Qwen3.5-2B gemma-4-E2B-it; do
  echo "=== $m  started $(date +%H:%M)"
  python audit_invalid.py --run $D/e0/${m}_val_nothink_s0.jsonl --eval-dir $D/eval --split val --step1-dir data/step1 --step2-dir $D/step2 2>&1 | grep -v "^  [0-9]"
done > $D/audit_report_rest.txt
echo "ALL DONE $(date)" >> $D/audit_report_rest.txt
