# sw_common.sh - 2026-12-14. Shared settings and setup for the StillWrong transfer evaluation (sourced by sw_gen.sh,
# sw_rejudge.sh, sw_status.sh). Never edit while cron runs the chains: write sw_common.sh.new, then mv.
#   ~/sw/ (shared home, read by every machine):
#     data/        converted set (sw_prepare.py): step1/graph_tree_problems.parquet, eval/test_*.parquet, manifest.json
#     testlib.h    copied once from rouget's step2/cache (same testlib as all our judging)
#     jobs.txt     the runs, in priority order: "JOB MODEL" (MODEL = merged model folder name, or a Hugging Face id)
#     models.txt   where each model is: "JOB HOST PATH" (HOST = hf for a Hugging Face id); written by sw_locate.sh
#     queue/       JOB.claim/host (which machine generates it), JOB.gen_done, JOB.judged
#   /Data/$USER/ on each machine: sw_data/ (local copy of ~/sw/data), sw_cache/ (judge compile cache), sw_models/
#     (copied models, deleted when their run is generated), e0_sw/ (outputs), sw_gen.log / sw_rejudge.log
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
D=${D:-/Data/mohamed.khalil}
REPO=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
SW=$HOME/sw
Q=$SW/queue
H=$(hostname -s)
ME=$(id -un)
export TMPDIR=$D/tmp; mkdir -p $TMPDIR 2>/dev/null   # 2026-12-14: /tmp was full on epervier; our temporary files go to /Data
N_ANSWERS=32
# Expected answer lines per output file: targets x 32 (run_e0.py writes one line per answer, also for skipped prompts).
expected_lines() { echo $(( $($PY -c "import pyarrow.parquet as pq; print(pq.read_metadata('$D/sw_data/eval/test_targets.parquet').num_rows)") * N_ANSWERS )); }
jobs_in_order() { grep -vE '^\s*(#|$)' $SW/jobs.txt | awk '{print $1}'; }
model_of() { grep -vE '^\s*(#|$)' $SW/jobs.txt | awk -v j=$1 '$1 == j {print $2}'; }
out_name() { echo "$(basename $(model_of $1))_test_nothink_s0_p4.jsonl"; }   # run_e0.py's run_name for these runs
# Local data, once per machine: copy of ~/sw/data (checked against its manifest) and the judge cache with precompiled
# headers (label_targets.prepare_cache, the same as for all our judging). Returns 1 (after saying why) if impossible.
sw_setup() {
  if [ ! -f $D/sw_data/manifest.json ] || ! cmp -s $D/sw_data/manifest.json $SW/data/manifest.json; then
    [ -f $SW/data/manifest.json ] || { echo "no $SW/data (run sw_prepare.py first)"; return 1; }
    [ -d $D/sw_data ] && { echo "STOP: $D/sw_data differs from $SW/data: the set must not change between runs"; return 1; }
    cp -r $SW/data $D/sw_data || return 1
  fi
  if [ ! -f $D/sw_cache/testlib.h.gch ]; then
    mkdir -p $D/sw_cache || return 1
    [ -f $D/sw_cache/testlib.h ] || cp $SW/testlib.h $D/sw_cache/testlib.h || return 1
    (cd $REPO && $PY -c "import label_targets as lt; from pathlib import Path; lt.prepare_cache(Path('$D/sw_cache'), None)") >> $D/sw_setup.log 2>&1 || { echo "judge cache: preparation failed, see $D/sw_setup.log"; return 1; }
    [ -f $D/sw_cache/testlib.h.gch ] || { echo "judge cache: testlib.h.gch missing after preparation, see $D/sw_setup.log"; return 1; }
  fi
  return 0
}
