#!/bin/bash
# sw_status.sh - 2026-12-14. Where the StillWrong transfer evaluation stands (read-only), from any room machine:
#   bash sw_status.sh
# One line per job: who claimed it, answer lines written / expected on that machine, whether its run_e0.py is running
# there, generated, judged on rouget. Then the last lines of rouget's sw_rejudge.log.
# A job claimed by a machine that died (no run_e0.py for a long time, no progress) can be handed to another machine:
#   rm -r ~/sw/queue/<JOB>.claim        # the next free machine takes it and starts it from zero
source $HOME/Documents/PSC/Graph_expert/build_graph_dataset/sw_common.sh || exit 1
WANT=$(( $($PY -c "import pyarrow.parquet as pq; print(pq.read_metadata('$SW/data/eval/test_targets.parquet').num_rows)") * N_ANSWERS ))
printf '%-10s %-24s %-10s %-17s %-8s %-6s %s\n' JOB MODEL HOST LINES RUNNING GEN JUDGED
for j in $(jobs_in_order); do
  h=$(cat $Q/$j.claim/host 2>/dev/null)
  lines="-"; running="-"
  if [ -n "$h" ] && [ ! -f $Q/$j.gen_done ]; then
    r=$(timeout 20 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "cat /Data/$ME/e0_sw/$(out_name $j) 2>/dev/null | wc -l; pgrep -u $ME -fc '[r]un_e0.py --model' ; ls /Data/$ME/sw_gen_state/$j.failed 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
    read -r l run fail <<< "$r"
    lines="${l:-?}/$WANT"; running=$([ "${run:-0}" -gt 0 ] && echo yes || echo no); [ "${fail:-0}" -gt 0 ] && running=FAILED
  fi
  gen=$([ -f $Q/$j.gen_done ] && echo yes || echo -)
  jud=$([ -f $Q/$j.judged ] && echo "$(cat $Q/$j.judged)" || echo -)
  printf '%-10s %-24s %-10s %-17s %-8s %-6s %s\n' $j "$(basename $(model_of $j))" "${h:--}" "$lines" "$running" "$gen" "$jud"
done
echo "== rouget, sw_rejudge.log:"; timeout 20 ssh -n -o BatchMode=yes -o ConnectTimeout=5 rouget "tail -4 /Data/$ME/sw_rejudge.log 2>/dev/null"
