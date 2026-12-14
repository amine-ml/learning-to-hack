#!/bin/bash
# sw_book_at.sh - 2026-12-14. Books generation machines for the StillWrong evaluation in rounds, starting at 18:00 sharp,
# until N machines run the chain. Scheduled from rouget with `at` (the at queue survives the nightly cleanups):
#   bash sw_book_at.sh schedule        # once, before 18:00: rounds at 18:00, 18:15, 18:30, 19:00, 20:00, 21:00
#   bash sw_book_at.sh round           # one round now (what each scheduled round runs)
#   N=7 by default (one job ~4.3 h, 14 jobs ~60 GPU-hours: 7 machines finish in about one night)
# A round:
#   1. counts the machines already enlisted (sw_gen.sh line in ~/crontab_saved_<host>); stops if >= N
#   2. sw_book.sh (book_gpu.sh + chain line) on the missing number, trying hosts in this order, skipping enlisted ones:
#        PRIMARY: machines we used, with our env, most of them holding a model of the queue (no copy needed):
#                 loriol (dapo9, dapo12), linotte (dapo10, dapo11), traquet (dapo6), anguille (dapo13),
#                 gardon (dapo14), ablette (dapo16), thon
#        BACKUP:  the other machines of rooms 31 and 34 (DSI list of room computers; our GPU machines are there)
#      Never rouget (judging), carrelet (crashed 5 times on 11 Dec), ombrette (your VS Code session).
#      book_gpu.sh's own rules hold: >= 20 GiB GPU free, nobody else's real job, our env on /Data.
#   3. if still short: on up to 3 BACKUP hosts without our env, whose GPU is free (at most 4,000 MiB used, as in book_gpu.sh)
#      and whose /Data has >= 25 GB free (env 9.4 GB + 10 GB that sw_gen.sh needs to copy a model + margin), starts a copy of the env from rouget (rsync into envs/hack.part, then mv to
#      envs/hack, so a half-copied env is never used); the next round can book them. Copies only into /Data/$USER.
# Log: /Data/$USER/sw_book.log (on rouget). Cancel the remaining rounds: touch /Data/$USER/sw_book.off
ME=$(id -un)
DIR=$HOME/Documents/PSC/Graph_expert/build_graph_dataset
D=/Data/$ME
LOG=$D/sw_book.log
N=${N:-7}
PRIMARY="loriol linotte traquet anguille gardon ablette thon"
BACKUP="nandou kamiche quiscale urabu mouette harpie albatros autruche bengali coucou dindon epervier faisan gelinotte
hibou jabiru perdrix quetzal rouloul sitelle verdier raie barbue brochet anchois barbeau baudroie gymnote labre lieu lotte
mulet murene piranha requin roussette saumon silure sole truite"
say() { echo "$(date '+%F %T') $*" >> $LOG; }
enlisted() { for h in $PRIMARY $BACKUP; do grep -qs "sw_gen.sh" ~/crontab_saved_$h && echo $h; done; }

case ${1:-round} in
schedule)
  [ "$(hostname -s)" = rouget ] || { echo "schedule it on rouget"; exit 1; }
  for t in 18:00 18:15 18:30 19:00 20:00 21:00; do echo "bash $DIR/sw_book_at.sh round" | at $t today 2>&1 | grep -v warning; done
  atq; echo "rounds scheduled; log: $LOG"
  ;;
round)
  exec 8>$D/sw_book.lock; flock -n 8 || { say "a previous round is still running: this one skipped"; exit 0; }
  [ -f $D/sw_book.off ] && { say "sw_book.off: round skipped"; exit 0; }
  have=$(enlisted | wc -l)
  [ $have -ge $N ] && { say "round: $have machines enlisted ($(enlisted | tr '\n' ' ')), nothing to do"; exit 0; }
  need=$((N - have))
  cands=$(for h in $PRIMARY $BACKUP; do grep -qs "sw_gen.sh" ~/crontab_saved_$h || echo $h; done | tr '\n' ' ')
  say "round: $have enlisted, booking $need more"
  OUT=$(cd $DIR && bash sw_book.sh $need $cands 2>&1)
  echo "$OUT" | grep -E "BOOKED|already|skipped|no answer|==" | sed 's/^/    /' >> $LOG
  have=$(enlisted | wc -l)
  say "after booking: $have enlisted ($(enlisted | tr '\n' ' '))"
  [ $have -ge $N ] && exit 0
  # 3. env copies on backups (at most 3 running at once)
  for m in $D/sw_envcopy.*; do   # a copy is finished once envs/hack exists and envs/hack.part is gone
    [ -f "$m" ] || continue; h=${m##*.}
    timeout 20 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "test -x /Data/$ME/envs/hack/bin/python && test ! -d /Data/$ME/envs/hack.part" 2>/dev/null \
      && { say "  $h: env copy done"; mv $m $D/sw_envdone.$h; }
  done
  running=$(for h in $BACKUP; do [ -f $D/sw_envcopy.$h ] && echo $h; done | wc -l)
  for h in $(echo "$OUT" | grep "our env is not on its /Data" | cut -d: -f1); do
    [ $running -ge 3 ] && break
    case " $BACKUP " in *" $h "*) ;; *) continue ;; esac
    [ -f $D/sw_envcopy.$h ] && continue
    st=$(timeout 30 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "
      others=0; for p in \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        u=\$(ps -o user:32= -p \$p | tr -d ' '); [ -n \"\$u\" ] && [ \"\$u\" != $ME ] && others=1; done
      used=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
      mkdir -p /Data/$ME 2>/dev/null; free=\$(df -BG --output=avail /Data 2>/dev/null | tail -1 | tr -dc 0-9)
      echo \${used:-none} \$others \${free:-0}" 2>/dev/null)
    read -r used others free <<< "$st"
    if [ "$used" = none ] || [ -z "$used" ] || [ "$used" -gt 4000 ] || [ "${free:-0}" -lt 25 ]; then
      say "  $h: no env copy (GPU used ${used:-?} MiB, other users $others, /Data free ${free:-?} GB)"; continue
    fi
    touch $D/sw_envcopy.$h
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "hostname -s; mkdir -p /Data/$ME/envs && nohup bash -c 'rsync -a rouget:/Data/$ME/envs/hack/ /Data/$ME/envs/hack.part/ && mv /Data/$ME/envs/hack.part /Data/$ME/envs/hack' > /Data/$ME/envcopy.log 2>&1 < /dev/null &" > /dev/null 2>&1 \
      && { say "  $h: env copy started from rouget (GPU free, /Data ${free} GB free); bookable at the next round"; running=$((running + 1)); } \
      || { say "  $h: could not start the env copy"; rm -f $D/sw_envcopy.$h; }
  done
  ;;
esac
