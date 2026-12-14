#!/bin/bash
# gpu_h.sh - 2026-12-11. Reserves this machine's GPU for us between our own jobs, the way the administration
# allows (Amine, 2026-12-11: no scheduler; keep a program that holds the GPU memory, restarted by a cron watchdog).
#   bash gpu_h.sh start     # cron, every minute: starts gpu_h.py if the conditions below hold
#   bash gpu_h.sh release   # called by our launchers (keep_dapo_alive.sh, eval_seeds.sh, eval_v2.sh) just
#                              # before their GPU check: stops the holder and waits until its memory is free
#   bash gpu_h.sh status    # what the holder is doing here
#   touch /Data/$USER/gpu_h.off   # stop holding on this machine (the holder exits within 15 s; no restart)
# start holds only when ALL of these are true:
#   - our hours: weekdays 18:00-07:55, weekends all day (the holder also exits by itself at weekday 07:55:
#     the rooms are for classes in the day)
#   - no GPU job of ours runs or is being launched (training, generation, merge, or one of their launchers)
#   - no release in the last 3 minutes (gives a launcher time to start its job; avoids a start/release loop)
#   - nobody else has a real job on the GPU: other users are tolerated only while the GPU has at most 4,000 MiB
#     in use (desktop or streaming sessions, as with the keepalive .share rule); we never take memory beside a
#     real job, and never stop anyone's process
#   - no gpu_h.off file
# The holder keeps 1.5 GiB free (margin for small sessions). Limit: it cannot cover the nightly cleanups (00:32,
# 06:32), which kill it with every other process of ours; there the re-arm relaunches our job within 1-2 minutes.
# Install: this line in the crontab AND in ~/crontab_saved_<host> (rearm_dapo.sh puts it back after cleanups):
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/gpu_h.sh start
# Log: /Data/$USER/gpu_h.log
CMD=${1:-start}
D=${D:-/Data/mohamed.khalil}
P=${P:-$HOME/Documents/PSC/Graph_expert/build_graph_dataset}
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
ME=$(id -un)
H=$(hostname -s)
LOG=$D/gpu_h.log
say() { echo "$(date '+%F %T') $H gpu_h: $*" >> $LOG; }
holder() { pgrep -u $ME -f "gpu_h[.]py"; }
[ -d $D ] || exit 0

case $CMD in
release)
  touch $D/gpu_h.released
  pids=$(holder | tr '\n' ' ')
  [ -z "$pids" ] && exit 0
  by=$(ps -o args= -p $PPID 2>/dev/null | grep -oE '[a-z_0-9]+\.sh( [0-9]+)?' | head -1)
  kill $pids 2>/dev/null
  for i in $(seq 30); do
    still=""
    for p in $pids; do kill -0 $p 2>/dev/null && still="$still $p"; done
    ongpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -xE "$(echo $pids | tr ' ' '|')")
    if [ -z "$still" ] && [ -z "$ongpu" ]; then sleep 2; say "released for ${by:-a launcher} (pid $pids)"; exit 0; fi
    sleep 1
  done
  kill -9 $pids 2>/dev/null; sleep 3
  say "released with kill -9 for ${by:-a launcher} (pid $pids did not stop in 30 s)"
  ;;
start)
  exec 9>$D/gpu_h.lock
  flock -n 9 || exit 0
  sleep ${START_DELAY:-20}   # cron, at and our launchers all fire at second 0: look 20 s later, when they are done
  [ -f $D/gpu_h.off ] && exit 0
  NOW=$((10#$(date +%H%M)))
  if [ $(date +%u) -le 5 ] && [ $NOW -ge 755 ] && [ $NOW -lt 1800 ]; then exit 0; fi
  [ -n "$(holder)" ] && exit 0
  pgrep -u $ME -f "train_dapo.py|run_e0.py --model|merge_lora.py|dapo[0-9]+_run.sh|dapo_tonight.sh|keep_dapo_alive.sh|rearm_dapo.sh|eval_seeds.sh|eval_v2.sh|eval_dapo[0-9]*.sh|eval32" > /dev/null && exit 0
  if [ -f $D/gpu_h.released ] && [ $(( $(date +%s) - $(stat -c %Y $D/gpu_h.released) )) -lt 180 ]; then exit 0; fi
  OTHERS=""
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
    [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
  done
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  [ -n "$USED" ] || exit 0                                            # no NVIDIA GPU / driver problem
  if [ -n "$OTHERS" ] && [ "$USED" -gt ${OTHERS_MAX_MIB:-4000} ]; then exit 0; fi   # someone's real job: leave it
  say "starting the holder (GPU ${USED} MiB used${OTHERS:+, other users:$OTHERS})"
  cd $P && nohup $PY gpu_h.py --margin-gib ${MARGIN_GIB:-1.5} >> $LOG 2>&1 9>&- &
  ;;
status)
  pids=$(holder | tr '\n' ' ')
  echo "$H holder: ${pids:-none}  off file: $([ -f $D/gpu_h.off ] && echo PRESENT || echo none)  GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
  tail -2 $LOG 2>/dev/null
  ;;
*) echo "usage: bash gpu_h.sh start|release|status"; exit 1 ;;
esac
