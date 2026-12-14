#!/bin/bash
# rearm_h.sh - 2026-12-11. Keeps the GPU reservation (gpu_h.sh) alive on a machine that runs no job of ours yet.
# rearm_dapo.sh does not fit there: it also runs keep_dapo_alive.sh for a run number and would try to launch a run.
# Runs from `at` (its own queue: it survives the nightly cleanups that wipe the crontab), every minute:
#   1. puts back every line of ~/crontab_saved_<host> missing from the crontab (created with the gpu_h.sh watchdog
#      line if missing)
#   2. schedules itself again in one minute (no duplicate if a job running this script is already pending)
#   3. runs gpu_h.sh start once (it waits 20 s, then checks its own conditions: our hours, no job of ours,
#      no other user's real job, no gpu_h.off)
#   bash rearm_h.sh                 # first call: installs and schedules (an @reboot line also calls it after a reboot)
#   touch /Data/$USER/rearm.off     # stop re-arming on this machine (same switch as rearm_dapo.sh)
# Log: /Data/$USER/gpu_h.log, lines "rearm_h: ..." (only when it changes something).
D=/Data/$(id -un)
DIR=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
H=$(hostname -s)
SAVED=$HOME/crontab_saved_$H
mkdir -p $D
log() { echo "$(date '+%F %T') $H rearm_h: $*" >> $D/gpu_h.log; }
[ -f $D/rearm.off ] && { log "rearm.off present: nothing done, not rescheduled"; exit 0; }

if [ ! -f $SAVED ]; then
  echo '* * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/gpu_h.sh start' > $SAVED
  log "created $SAVED with the gpu_h.sh watchdog line"
fi
CUR=$(crontab -l 2>/dev/null)
added=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if ! printf '%s\n' "$CUR" | grep -qxF -- "$line"; then CUR=$(printf '%s\n%s' "$CUR" "$line"); added=$((added + 1)); fi
done < $SAVED
if [ $added -gt 0 ]; then
  printf '%s\n' "$CUR" | sed '/^$/d' | crontab - && log "crontab: $added line(s) put back"
fi

pending=0
for j in $(atq 2>/dev/null | awk '$(NF-1) != "=" {print $1}'); do   # "=" = running now (this very job)
  at -c $j 2>/dev/null | grep -q "rearm_h.sh" && pending=1
done
if [ $pending = 0 ]; then
  echo "bash $DIR/rearm_h.sh" | at now + 1 minute 2>/dev/null || log "WARNING: could not schedule the next re-arm with at"
fi

bash $DIR/gpu_h.sh start
