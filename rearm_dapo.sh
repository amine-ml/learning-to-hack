#!/bin/bash
# rearm_dapo.sh - puts the DAPO watchdog back after the room machines' cleanups (processes killed,
# crontab deleted; the at queue survives). Runs from `at` every minute:
#   1. puts back every line of ~/crontab_saved_<host> missing from the crontab;
#   2. runs the watchdog once (relaunches the run from its last checkpoint; it still refuses weekday
#      daytime, other users' GPU jobs, more than 4 launches in 3 h, a .stop file);
#   3. schedules itself again one minute later; no duplicate pending job (the running job itself,
#      queue "=", is ignored: that was the bug that stopped the hourly version after one run).
#   bash rearm_dapo.sh 7 (rouget) | bash rearm_dapo.sh 6 (traquet) | touch /Data/$USER/rearm.off = stop
N=${1:?usage: bash rearm_dapo.sh RUN_NUMBER}
D=/Data/$(id -un)
DIR=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
H=$(hostname -s)
SAVED=$HOME/crontab_saved_$H
log() { echo "$(date '+%F %T') $H rearm: $*" >> $D/keepalive.log; }

if [ -f $D/rearm.off ]; then log "rearm.off present: nothing done, not rescheduled"; exit 0; fi

# 1. crontab: the saved lines for this machine (created on the first call if missing)
if [ ! -f $SAVED ]; then
  echo '* * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/keep_dapo_alive.sh '"$N" > $SAVED
  log "created $SAVED with the watchdog line for run $N"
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

# 2. the watchdog, once, now
bash $DIR/keep_dapo_alive.sh $N

# 3. again in one minute; no duplicate if a pending job already runs this script; logged only on failure
pending=0
for j in $(atq 2>/dev/null | awk '$(NF-1) != "=" {print $1}'); do   # "=" = running now (this very job)
  at -c $j 2>/dev/null | grep -q "rearm_dapo.sh" && pending=1
done
if [ $pending = 0 ]; then
  echo "bash $DIR/rearm_dapo.sh $N" | at now + 1 minute 2>/dev/null || log "WARNING: could not schedule the next re-arm with at"
fi
