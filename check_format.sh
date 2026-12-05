cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
D=/Data/mohamed.khalil
A="--split val --eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2 --out-dir $D/e0"
for m in Qwen/Qwen3.5-2B Qwen/Qwen3-1.7B google/gemma-4-E2B-it; do
  python run_e0.py --rejudge --prompt-version 3 --model $m $A 2>&1 | grep -E "re-judging|changed"
done
for m in Qwen/Qwen3-1.7B google/gemma-4-E2B-it; do
  python run_e0.py --model $m $A --gpu-memory-utilization 0.85 2>&1 | tee -a $D/e0_v4.log | grep -E "targets\]"
done
python run_e0.py --summarize --out-dir $D/e0 --eval-dir $D/eval > /dev/null
echo "ALL DONE $(date)"
