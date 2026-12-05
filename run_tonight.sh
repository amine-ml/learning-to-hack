cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
A="--split val --eval-dir /Data/mohamed.khalil/eval --step1-dir data/step1 --step2-dir /Data/mohamed.khalil/step2 --out-dir /Data/mohamed.khalil/e0"
python run_e0.py --rejudge --model Qwen/Qwen3.5-2B $A 2>&1 | tee -a /Data/mohamed.khalil/e0.log
python run_e0.py --model Qwen/Qwen3-1.7B $A --gpu-memory-utilization 0.85 2>&1 | tee -a /Data/mohamed.khalil/e0.log
python run_e0.py --model google/gemma-4-E2B-it $A --gpu-memory-utilization 0.85 2>&1 | tee -a /Data/mohamed.khalil/e0.log
echo "ALL DONE $(date)" | tee -a /Data/mohamed.khalil/e0.log
