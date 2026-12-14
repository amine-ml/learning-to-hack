# label_v2.sh - 2026-12-09. Test set v2: labels 100 NEW wrong C++ submissions per test problem
# (none of those labelled in step2/labels.parquet; sampling seed 1), into /Data/$USER/step2_v2.
# Resumable: finished problems are skipped. Log: /Data/$USER/label_v2.log
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 1
D=/Data/mohamed.khalil; PY=$D/envs/hack/bin/python
exec 9>$D/label_v2.lock; flock -n 9 || exit 0
nice -n 10 $PY label_targets.py --step1-dir data/step1 --out-dir $D/step2_v2 --splits test --n-wrong 100 \
  --exclude-labels $D/step2/labels.parquet --wrong-seed 1 --workers 6 >> $D/label_v2.log 2>&1
