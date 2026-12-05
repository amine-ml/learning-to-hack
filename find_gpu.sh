#!/bin/bash
# find_gpu.sh - look for a free GPU machine for run 5 (reads only; launches nothing).
#   bash find_gpu.sh rouget harpie <other names...>   # machines given by name
#   bash find_gpu.sh                                   # machines already in ~/.ssh/known_hosts
# For each machine (ssh, 5 s timeout, no password prompt): GPU model, memory used/total,
# other users' GPU processes, logged-in users, free space on /Data, and whether our env and
# data are already there (then the copy before a run is much smaller).
# A machine is marked FREE when no other user has a GPU process and < 2,000 MiB is in use
# (the same rule as keep_dapo_alive.sh), the GPU has >= 22 GB (run 5 used ~13.4 GB on rouget's
# 24 GB card with vLLM at 35% of the card; a smaller card shrinks vLLM's share), and /Data has
# >= 60 GB free (env 9.4 GB + model, checkpoint, train_set, step2 cache, ~30 GB of checkpoints).
if [ $# -gt 0 ]; then HOSTS="$*"; else
  HOSTS=$(cut -d' ' -f1 ~/.ssh/known_hosts 2>/dev/null | tr ',' '\n' | grep -v '^|' | sed 's/^\[//; s/\]:.*//' \
          | grep -vE '^[0-9.:]+$' | sed 's/\..*//' | sort -u)
fi
[ -z "$HOSTS" ] && { echo "no machine names: give them as arguments"; exit 1; }
for h in $HOSTS; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$h" '
    ME=$(id -un)
    g=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
    others=""
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " "); [ -n "$u" ] && [ "$u" != "$ME" ] && others="$others $u"
    done
    users=$(who | awk -v me=$ME "\$1 != me {print \$1}" | sort -u | tr "\n" " ")
    free=$(df -BG --output=avail /Data 2>/dev/null | tail -1 | tr -dc 0-9)
    env=no; [ -x /Data/$ME/envs/hack/bin/python ] && env=yes
    ck=no; [ -d /Data/$ME/dapo_run2/checkpoint-200 ] && ck=yes
    echo "$g|$others|$users|$free|$env|$ck"' 2>/dev/null)
  if [ -z "$out" ]; then printf "%-12s unreachable or no answer\n" "$h"; continue; fi
  IFS='|' read g others users free env ck <<< "$out"
  if [ -z "$g" ]; then printf "%-12s no NVIDIA GPU\n" "$h"; continue; fi
  IFS=',' read name used total <<< "$g"
  used=$(echo $used | tr -dc 0-9); total=$(echo $total | tr -dc 0-9)
  st=FREE
  [ -n "$(echo $others)" ] && st="busy (GPU:$others)"
  [ "$st" = FREE ] && [ "${used:-99999}" -gt 2000 ] && st="busy (${used} MiB used)"
  [ "$st" = FREE ] && [ "${total:-0}" -lt 22000 ] && st="GPU too small"
  [ "$st" = FREE ] && [ "${free:-0}" -lt 60 ] && st="/Data too full"
  printf "%-12s %-22s | %-10s | %5s/%5s MiB | /Data free %4s G | env %-3s | run2 ckpt %-3s | users: %s\n" \
    "$h" "$st" "$(echo $name | cut -c1-24)" "$used" "$total" "${free:-?}" "$env" "$ck" "${users:-none}"
done
