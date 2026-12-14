#!/bin/bash
# sw_overview.sh - 2026-12-14. One read-only look at the whole StillWrong evaluation, from rouget:
#   bash sw_overview.sh
# 1. booking: machines enlisted, env copies, last rounds, the every-minute booking line on rouget
# 2. per machine (enlisted + rouget + env copies): what runs (our job / model copy / holder), GPU, /Data free,
#    last chain line, cron lines present (they come back after the cleanups)
# 3. the job queue (sw_status.sh) and rouget's judging
# Patterns like '[r]un_e0.py' keep pgrep from matching the ssh command line itself.
# 4. WARNINGS: anything that needs you (failed job, machine doing nothing, missing cron line, ...)
ME=$(id -un)
D=/Data/$ME
R=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
WARN=""
warn() { WARN="$WARN\n  - $*"; }
ENL=$(for f in ~/crontab_saved_*; do grep -qs "sw_gen.sh" $f && echo ${f##*crontab_saved_}; done)
COPY=$(ls $D/sw_envcopy.* 2>/dev/null | sed 's/.*sw_envcopy\.//')
DONE=$(ls $D/sw_envdone.* 2>/dev/null | sed 's/.*sw_envdone\.//')
echo "=== $(date '+%F %T')  BOOKING"
echo "enlisted for generation ($(echo $ENL | wc -w)): $(echo $ENL)"
echo "env copies running: ${COPY:-none}    finished: ${DONE:-none}"
echo "every-minute booking on rouget: $(crontab -l 2>/dev/null | grep -c sw_book_at) cron line(s)"
[ "$(crontab -l 2>/dev/null | grep -c sw_book_at)" -ge 1 ] || warn "the every-minute booking line is not in rouget's crontab"
echo "last booking lines:"; grep -vE "still running: this one skipped" $D/sw_book.log 2>/dev/null | tail -4 | sed 's/^/    /'

echo; echo "=== MACHINES"
printf '%-9s %-8s %-30s %-16s %-7s %s\n' HOST HOLDER "OUR JOB / COPY" "GPU used,util" "/Data" "CRON(gen,hold)"
for h in $ENL rouget $COPY; do
  r=$(timeout 25 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "
    hold=\$(pgrep -u $ME -f '[g]pu_h[.]py' | head -1)
    job=\$(pgrep -u $ME -fa '[r]un_e0.py --model' | grep -oE -- '--model [^ ]+' | head -1 | sed 's/--model //; s#.*/##')
    rej=\$(pgrep -u $ME -fa '[r]un_e0.py --rejudge' | grep -oE -- '--model [^ ]+' | head -1 | sed 's/--model //')
    cp=\$(pgrep -u $ME -fa '^[r]sync' | grep -oE 'sw_models/[^ ]+|envs/hack[.a-z]*' | head -1)
    gpu=\$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    free=\$(df -BG --output=avail /Data 2>/dev/null | tail -1 | tr -dc 0-9)
    cg=\$(crontab -l 2>/dev/null | grep -cE 'sw_gen.sh|sw_rejudge.sh'); ch=\$(crontab -l 2>/dev/null | grep -c 'gpu_h.sh start')
    fail=\$(ls /Data/$ME/sw_gen_state/*.failed /Data/$ME/sw_rejudge_state/*.failed 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')
    last=\$(tail -1 /Data/$ME/sw_gen.log 2>/dev/null | cut -c12-140)
    echo \"\${hold:--}|\${job:+gen \$job}\${rej:+judge \$rej}\${cp:+copy \$cp}|\${gpu:--}|\${free:-?}G|\$cg,\$ch|\$fail|\$last\"" 2>/dev/null)
  if [ -z "$r" ]; then printf '%-9s %s\n' $h "NO ANSWER"; warn "$h does not answer ssh (asleep, rebooted or crashed?)"; continue; fi
  IFS='|' read -r hold what gpu free cron fail last <<< "$r"
  printf '%-9s %-8s %-30s %-16s %-7s %s\n' $h "$hold" "${what:--}" "$gpu" "$free" "$cron"
  [ -n "$last" ] && case " $ENL " in *" $h "*) echo "          last: $last";; esac
  [ -n "$fail" ] && warn "$h: FAILED job(s): $fail (see /Data/$ME/sw_gen.log there)"
  case " $ENL " in *" $h "*)
    [ "${cron%,*}" -ge 1 ] || warn "$h: sw_gen.sh line missing from its crontab (rearm_h.sh should put it back within a minute)"
    [ "$hold" = - ] && [ -z "$what" ] && warn "$h: no job, no copy and no holder: idle (no job left, GPU busy, or waiting: see its last line)";;
  esac
done

echo; echo "=== JOBS"; bash $R/sw_status.sh 2>/dev/null | grep -v "^== rouget"
echo; echo "=== JUDGING ON ROUGET (sw_rejudge.log)"; tail -3 $D/sw_rejudge.log 2>/dev/null || echo "    nothing judged yet (first files expected around 22:30)"

echo; echo "=== WARNINGS"
[ -n "$WARN" ] && echo -e "$WARN" || echo "  none: everything is running or waiting normally"
