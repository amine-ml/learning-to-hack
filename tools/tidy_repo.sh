#!/bin/bash
# tools/tidy_repo.sh - 2026-12-12, updated 2026-12-14 (every file of the repo folder classified; StillWrong scripts
# kept; test set 2's parquet files no longer hidden by .gitignore). Brings the repository to "what built the paper's
# 2B study + the StillWrong evaluation in progress", without deleting anything on disk. Run from the repository root,
# BEFORE collect_results.sh and the commit:
#   bash tools/tidy_repo.sh            # shows what it would do, changes nothing
#   bash tools/tidy_repo.sh --apply    # does it
# What it does:
#   1. checks that every file of KEEP is present (prints MISSING ... otherwise)
#   2. stops tracking the files of DROP: git rm --cached, then adds them to .gitignore. The files STAY on disk:
#      some may still be read by a crontab, and a moved or deleted file would break a running chain. They also stay
#      in the git history of the first commit.
#   3. .gitignore: adds the patterns below, and "!eval_set_v2/*.parquet" (without it, "*.parquet" hides test set 2)
#   4. lists files that are in neither list ("?"), so nothing unknown gets committed by "git add -A" without a look
# It never touches the working files, never commits, never pushes.
set -u
set -f   # no filename globbing: the patterns below must reach .gitignore as written
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
[ -d .git ] && [ -f README.md ] && [ -d tools ] || { echo "run this from the repository root"; exit 1; }

KEEP="README.md SCRIPTS.md PREREGISTRATION.md .gitignore
build_graph_dataset.py split_dataset.py label_targets.py label_v2.sh build_eval_set.py judge.py run_e0.py
audit_validators.py audit_invalid.py
tonight.sh build_sft.py train_sft.py sft_tonight.sh sft_eval_tonight.sh after_test_tonight.sh merge_lora.py
train_dapo.py dapo2_run.sh dapo5_run.sh dapo6_run.sh dapo7_run.sh
dapo9_run.sh dapo10_run.sh dapo11_run.sh dapo12_run.sh dapo13_run.sh dapo14_run.sh dapo15_run.sh dapo16_run.sh
eval_dapo.sh eval32.sh eval_dapo2_seed0.sh eval32_dapo5.sh eval_dapo6.sh eval_dapo7.sh eval_dapo9.sh eval_dapo10.sh
eval_dapo11.sh eval_dapo12.sh eval_seeds.sh eval_v2.sh rejudge_dapo.sh rejudge_dapo6.sh rejudge_v2.sh rejudge_seeds.sh
passk_stats.py pooled_stats.py pooled_seeds.py seed_stats.py variance_parts.py compare_methods.py paired_stats.py
build_stats.py
keep_dapo_alive.sh rearm_dapo.sh rearm_h.sh gpu_h.sh gpu_h.py book_gpu.sh
sw_prepare.py sw_info.py tag_inventory.py sw_common.sh sw_gen.sh sw_rejudge.sh sw_locate.sh sw_book.sh sw_book_at.sh
sw_status.sh sw_overview.sh
docs/passk_note.tex docs/passk_note.pdf
paper/fig_passk.py results/results_all.tex results/results_all.pdf
tools/collect_results.sh tools/make_index.py tools/tidy_repo.sh"

# Why each is dropped:
#   dapo_tonight.sh dapo_tonight.out  run 1 (8 answers per target, not in the paper) and the one-off TRL install
#   dapo8_run.sh eval_dapo8.sh measure_repexp.py   run 8 (RepExp): prepared, never run
#   patch_v2.py patch_v2b.py patch_wait.py         one-off patches, already applied to the kept scripts
#   install_ov.sh install_sw.sh       one-off installers; the scripts they wrote are kept
#   live_e0.py watch_dapo.py watch.out measure_prompts.py mem_test.py mem_test_*.json gpu_burn_test.py test_vllm.py
#                                     diagnostics used while setting things up (model memory, prompt lengths, GPU)
#   check_coverage.py check_format.sh inspect_ccplus.py debug_generator.py e0_check_report.txt
#                                     exploration and debugging before labelling (19-23 Nov)
#   overnight.sh run_tonight.sh run_audit.sh rejudge_compare.sh   early launchers (21-23 Nov, before the final model
#                                     and pipeline; superseded by tonight.sh and the eval chains)
#   rejudge_after_cleanup.sh          one-off restart of a re-judging killed by a cleanup (6 Dec)
#   scan_machines.sh find_gpu.sh gpu_users.sh gpu_hw.sh   machine finding (book_gpu.sh and rearm_h.sh are kept: the
#                                     StillWrong chain calls them)
#   docs/summary_2026-12-01.*         superseded summary (single-seed numbers); results/results_all.* replaces it
#   results/results_table.*           superseded by results/results_all.*
#   results/answers_8/ runs/dapo_run1/ runs/dapo_run8/   8-answer evaluation and runs not in the paper
DROP="dapo_tonight.sh dapo_tonight.out dapo8_run.sh eval_dapo8.sh measure_repexp.py
patch_v2.py patch_v2b.py patch_wait.py install_ov.sh install_sw.sh
live_e0.py watch_dapo.py watch.out measure_prompts.py mem_test.py gpu_burn_test.py test_vllm.py
mem_test_gemma-4-E2B-it.json mem_test_Qwen3-1.7B.json mem_test_Qwen3.5-2B.json mem_test_Qwen3.5-2B_alllinear.json
check_coverage.py check_format.sh inspect_ccplus.py debug_generator.py e0_check_report.txt
overnight.sh run_tonight.sh run_audit.sh rejudge_compare.sh rejudge_after_cleanup.sh
scan_machines.sh find_gpu.sh gpu_users.sh gpu_hw.sh scan_free.sh install_rj.sh install_bk.sh install_gpu_h.sh
install_eval_seeds.sh judge_all.sh inventory_ccplus.py
docs/summary_2026-12-01.tex docs/summary_2026-12-01.pdf
results/results_table.tex results/results_table.pdf
results/answers_8 runs/dapo_run1 runs/dapo_run8"

# Patterns ignored everywhere (data, weights, backups, outputs of running chains)
PATTERNS="data/ *.safetensors *.bin checkpoint-*/ __pycache__/ *.jsonl.bak *.jsonl.bak.gz *.out *.new"

echo "== 1. files the repository must hold"
miss=0
for f in $KEEP; do [ -e "$f" ] || { echo "  MISSING $f"; miss=$((miss+1)); }; done
[ $miss = 0 ] && echo "  all present" || echo "  $miss missing (add them before committing)"

echo "== 2. files that leave the repository (kept on disk)"
for f in $DROP; do
  tracked=$(git ls-files -- "$f" | head -1)
  [ -z "$tracked" ] && [ ! -e "$f" ] && continue
  echo "  $f$([ -n "$tracked" ] && echo '  (tracked: untrack)' || echo '  (untracked: ignore)')"
  if [ $APPLY = 1 ]; then
    [ -n "$tracked" ] && git rm -r -q --cached -- "$f"
    grep -qxF "$f" .gitignore 2>/dev/null || echo "$f" >> .gitignore
  fi
done

echo "== 3. .gitignore"
for p in $PATTERNS '!eval_set_v2/*.parquet'; do
  grep -qxF -- "$p" .gitignore 2>/dev/null && continue
  echo "  add $p"
  [ $APPLY = 1 ] && echo "$p" >> .gitignore
done

echo "== 4. other files (neither kept nor dropped: look at them before git add -A)"
others=$( (git ls-files --others --exclude-standard; git ls-files) | sort -u)
n=0
for f in $others; do
  case "$f" in eval_set/*|eval_set_v2/*|results/stats/*|results/answers_32/*|results/answers_32_v2/*|runs/*) continue;; esac
  echo " $KEEP " | tr '\n' ' ' | grep -qF " $f " && continue
  skip=0; for d in $DROP; do { [ "$f" = "$d" ] || [[ "$f" == "$d"/* ]]; } && skip=1; done
  [ $skip = 1 ] && continue
  echo "  ? $f"; n=$((n+1))
done
[ $n = 0 ] && echo "  none"
[ $APPLY = 1 ] && echo "applied. Next: bash tools/collect_results.sh, then git status" || echo "dry run: nothing changed (add --apply)"
