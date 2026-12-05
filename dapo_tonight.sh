# dapo_tonight.sh - 2026-11-25. DAPO from the SFT epoch-2 model.
#  0. install TRL into the hack env without touching vLLM/transformers (--no-deps)
#  1. smoke test with vLLM generation (3 small steps): does TRL + vLLM + LoRA work with Qwen3.5?
#  2. if that fails: smoke test with transformers generation (slower fallback)
#  3. real run with whichever worked: up to 200 steps, checkpoint every 10 steps
# Start with:  nohup bash dapo_tonight.sh > /dev/null 2>&1 &
# Restart the same line after a reboot: the real run resumes from its last checkpoint.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
M=$D/sft_run1/Qwen3.5-2B-sft1-ep2
LOG=$D/dapo.log
A="--model $M --train-dir $D/train_set --step1-dir data/step1 --step2-dir $D/step2"
say() { echo "== $* $(date)" | tee -a $LOG; }

say "START"
if ! $PY -c "import trl" 2>/dev/null; then
  say "0. installing TRL (no dependency changes)"
  $PY -m pip freeze > $D/pip_before_trl.txt 2>/dev/null   # to restore if something breaks
  $PY -m pip install --no-deps trl >> $LOG 2>&1
fi
for pkg in accelerate datasets; do  # install only if missing, without upgrading what is there
  $PY -c "import $pkg" 2>/dev/null || $PY -m pip install --upgrade-strategy only-if-needed $pkg >> $LOG 2>&1
done
$PY -c "import trl, transformers, vllm, peft; print('versions: trl', trl.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, 'peft', peft.__version__)" >> $LOG 2>&1 \
  || { say "STOP: TRL cannot be imported in this environment (see the log)"; exit 1; }

MODE=""
if [ -d $D/dapo_run1 ]; then
  MODE=$(cat $D/dapo_run1/mode.txt 2>/dev/null)
fi
if [ -z "$MODE" ]; then
  say "1. smoke test, vLLM generation"
  rm -rf $D/dapo_smoke_vllm
  if $PY train_dapo.py $A --out-dir $D/dapo_smoke_vllm --max-steps 3 --prompts-per-step 4 --save-steps 2 \
       >> $LOG 2>&1 && [ -d $D/dapo_smoke_vllm/final ]; then
    MODE=vllm
  else
    say "vLLM smoke test failed; 2. smoke test, transformers generation"
    rm -rf $D/dapo_smoke_hf
    if $PY train_dapo.py $A --out-dir $D/dapo_smoke_hf --no-vllm --max-steps 2 --prompts-per-step 2 --save-steps 1 \
         >> $LOG 2>&1 && [ -d $D/dapo_smoke_hf/final ]; then
      MODE=hf
    fi
  fi
fi
if [ -z "$MODE" ]; then say "STOP: both smoke tests failed (see the log)"; exit 1; fi
say "smoke test OK with $MODE generation"
grep "^\[reward\]" $LOG | tail -3 >> $LOG

mkdir -p $D/dapo_run1 && echo $MODE > $D/dapo_run1/mode.txt
EXTRA=""; [ "$MODE" = hf ] && EXTRA="--no-vllm"
say "3. DAPO run ($MODE): up to 200 steps, 8 targets x 8 answers per step"
$PY train_dapo.py $A --out-dir $D/dapo_run1 $EXTRA --max-steps 200 --prompts-per-step 8 --save-steps 1 --keep-every 5 --no-sleep >> $LOG 2>&1
say "ALL DONE"
