#!/bin/bash
# keep_dapo_alive.sh - relaunches a DAPO run if it is not running (after a crash or a reboot).
# Run number as first argument (default 1): 1 = dapo_tonight.sh / dapo_run1, N = dapoN_run.sh / dapo_runN.
# It does nothing when:
#   - the run is finished (dapo_run<N>/final exists), or the file keepalive<N>.stop exists
#   - a GPU job of ours is already running (DAPO, an evaluation or a merge; a lock prevents two copies)
#   - it is between 07:30 and 18:00 on a weekday (machines not to be used then; weekends are free)
#   - another user has a process on the GPU, or more than 2,000 MiB of GPU memory is in use
#     (unless keepalive<N>.share exists: then other users are tolerated up to 4,000 MiB in use)
#   - it already launched 4 times in the last 3 hours (crash loop: it then creates keepalive<N>.stop)
# Everything it does is written to /Data/mohamed.khalil/keepalive.log
D=/Data/mohamed.khalil
P=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
ME=$(id -un)
LOG=$D/keepalive.log
N=${1:-1}
RUN=$D/dapo_run$N
if [ $N = 1 ]; then SCRIPT=dapo_tonight.sh; else SCRIPT=dapo${N}_run.sh; fi
LAUNCHES=$D/keepalive$N.launches
STOP=$D/keepalive$N.stop
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH
say() { echo "$(date '+%F %T') $(hostname -s) $*" >> $LOG; }

[ -d $D ] || exit 0
exec 9>$D/keepalive$N.lock
flock -n 9 || exit 0

[ -d $RUN/final ] && exit 0                               # finished
[ -f $STOP ] && exit 0                                    # stopped on purpose or after a crash loop
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 730 ] && [ $NOW -lt 1800 ]; then exit 0; fi  # weekday day hours
pgrep -u $ME -f "train_dapo.py|dapo_tonight.sh|dapo[0-9]_run.sh|run_e0.py|merge_lora.py" > /dev/null && exit 0   # GPU job of ours running

# GPU must be free of other users' jobs
bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/gpu_h.sh release   # 2026-12-11: our GPU holder gives way (gpu_h.sh)
OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
# Sharing allowed on purpose (2026-12-04, Amine): with keepalive<N>.share, other users' processes are
# tolerated while the GPU has at most SHARE_MAX_MIB (default 4,000) in use (~20 GB left; we need ~13.5).
SHARE=$D/keepalive$N.share
if [ -f $SHARE ] && [ "${USED:-99999}" -le "${SHARE_MAX_MIB:-4000}" ]; then
  [ -n "$OTHERS" ] && say "sharing the GPU with:$OTHERS (${USED} MiB used; $SHARE present)"
elif [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  say "not launching: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none})"
  exit 0
fi

# Crash-loop guard: at most 4 launches in 3 hours
touch $LAUNCHES
CUT=$(( $(date +%s) - 3*3600 ))
RECENT=$(awk -v c=$CUT '$1 > c' $LAUNCHES | wc -l)
if [ $RECENT -ge 4 ]; then
  say "STOP: run $N launched $RECENT times in 3 hours; it keeps failing (see its log). Delete $STOP to allow relaunches again."
  touch $STOP
  exit 0
fi

date +%s >> $LAUNCHES
LAST=$(ls -d $RUN/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1)
say "launching $SCRIPT (run $N, last checkpoint: ${LAST:-none})"
cd $P && nohup bash $SCRIPT > /dev/null 2>&1 &
