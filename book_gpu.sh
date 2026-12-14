#!/bin/bash
# book_gpu.sh - 2026-12-11. Books machines for us (GPU reservation allowed by the administration, Amine 2026-12-11):
# goes through the candidate machines in order and books the first N that are fit, from ombrette (shared home).
#   bash book_gpu.sh 3 traquet loriol harpie brochet ...
# A candidate is fit when, right now: it answers ssh; our Python env with torch is on its /Data
#   (/Data/$USER/envs/hack, needed by gpu_h.py); its GPU has >= 20 GiB free; at most 4,000 MiB are used by others
#   (small sessions; never beside someone's real job).
# Booking a machine = in ~/crontab_saved_<host>: the gpu_h.sh watchdog line (every minute) and an @reboot line for
#   rearm_h.sh; then rearm_h.sh once on the machine: it installs those lines in the crontab, re-arms itself every
#   minute through `at` (survives the cleanups) and starts the holder (gpu_h.py takes the free memory minus 1.5 GiB,
#   only weekdays 18:00-07:55 and weekends).
# Machines already holding are counted as booked. Unbook one: ssh <host> "touch /Data/$USER/gpu_h.off /Data/$USER/rearm.off"
N=${1:?usage: bash book_gpu.sh N host1 host2 ...}; shift
ME=$(id -un)
DIR='$HOME/Documents/PSC/Graph_expert/build_graph_dataset'
booked=0
for h in "$@"; do
  [ $booked -ge $N ] && break
  info=$(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "
    PY=/Data/$ME/envs/hack/bin/python
    [ -x \$PY ] || { echo 'NOENV'; exit 0; }
    pgrep -u $ME -f 'gpu_h[.]py' > /dev/null && { echo 'ALREADY'; exit 0; }
    others=0
    for p in \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
      u=\$(ps -o user:32= -p \$p | tr -d ' '); [ -n \"\$u\" ] && [ \"\$u\" != $ME ] && others=1
    done
    used=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    free=\$(\$PY -c 'import torch; print(int(torch.cuda.mem_get_info()[0] / 2**30))' 2>/dev/null)
    echo \"OK \${free:-0} \$used \$others\"" 2>/dev/null)
  case "$info" in
    "") echo "$h: no answer, skipped"; continue ;;
    NOENV) echo "$h: our env is not on its /Data, skipped (copy it first to use this machine)"; continue ;;
    ALREADY) echo "$h: already holding, counted as booked"; booked=$((booked + 1)); continue ;;
  esac
  read _ free used others <<< "$info"
  if [ "${free:-0}" -lt 20 ]; then echo "$h: only ${free:-?} GiB free, skipped"; continue; fi
  if [ "$others" = 1 ] && [ "${used:-99999}" -gt 4000 ]; then echo "$h: another user has a real job (${used} MiB used), skipped"; continue; fi
  S=~/crontab_saved_$h
  for L in "* * * * * bash $DIR/gpu_h.sh start" "@reboot sleep 120 && bash $DIR/rearm_h.sh"; do
    [ -f $S ] && grep -qxF "$L" $S || echo "$L" >> $S
  done
  r=$(timeout 90 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "hostname -s; bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/rearm_h.sh; sleep 15; echo re-arm \$(atq | wc -l) cron \$(crontab -l 2>/dev/null | grep -c gpu_h.sh) holder \$(pgrep -u $ME -fc 'gpu_h[.]py')" 2>&1 | tail -1)
  echo "$h: BOOKED (${free} GiB free before; $r)"
  booked=$((booked + 1))
done
echo "== $booked of $N machines booked"
