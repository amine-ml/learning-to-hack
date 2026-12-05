#!/bin/bash
# scan_machines.sh - 2026-12-02. Finds a second machine for DAPO run 6 (run 7 keeps rouget): enough
# free GPU memory and /Data space NOW, and how much OTHER people have used the machine lately.
# Reads only, launches nothing. Every machine is checked in parallel over ssh (5 s timeout, no
# password prompt, at most 25 connections at once).
#   bash scan_machines.sh                    # every machine of rooms 30-36 (DSI list, 2026-11-29)
#   bash scan_machines.sh rouget harpie      # only these
#   MIN_FREE_GB=20 MIN_DATA_GB=60 DAYS=14 bash scan_machines.sh    # thresholds (defaults)
#
# Per machine:
#   - GPU model, free VRAM now (total - used), the users of its GPU now
#   - /Data free space; whether our env and the SFT model are already on its /Data
#   - USAGE over the last DAYS days, from the login records (`last`, /var/log/wtmp): sessions by
#     OTHER users, how many distinct users and days, how many of those sessions started in our
#     hours (18:00-08:00 on weekdays, or any time at weekends), and the last such login
#   - people logged in now, and the 15-minute CPU load
# Limits: login records show who logged in (console or ssh), not who used the GPU: a job started
#   with nohup or cron runs on after its session ends, and records may be rotated (then fewer days
#   are visible). GPU jobs are only seen at the moment of the scan; scan again later (e.g. 18:00
#   and 22:00) to see if a machine stays free. A machine is MATCH on space and VRAM alone; the list
#   is sorted by usage, least used first.
# Thresholds: 20 GiB free VRAM (run 5 peaked at ~13.4 GB; --reserve-gpu leaves 7 GiB free), 60 GB on
#   /Data (env 9.4 GB + SFT model + train_set + step2 cache + ~30 GB of checkpoints).
MIN_FREE_GB=${MIN_FREE_GB:-20}
MIN_DATA_GB=${MIN_DATA_GB:-60}
DAYS=${DAYS:-14}
ALL="allemagne angleterre autriche belgique espagne finlande france groenland hollande hongrie irlande islande lituanie malte monaco pologne portugal roumanie suede
albatros autruche bengali coucou dindon epervier faisan gelinotte hibou harpie jabiru kamiche linotte loriol mouette nandou ombrette perdrix quetzal quiscale rouloul sitelle traquet urabu verdier
aerides barlia calanthe diuris encyclia epipactis gennaria habenaria isotria ipsea liparis lycaste malaxis neotinea oncidium ophrys orchis pleione pogonia serapias telipogon vanda vanilla xylobium zeuxine
ain allier ardennes carmor charente cher creuse dordogne doubs essonne finistere gironde indre jura landes loire manche marne mayenne morbihan moselle saone somme vendee vosges
ablette anchois anguille barbeau barbue baudroie brochet carrelet gardon gymnote labre lieu lotte mulet murene piranha raie requin rouget roussette saumon silure sole thon truite
acromion apophyse astragale atlas axis coccyx cote cubitus cuboide femur frontal humerus malleole metacarpe parietal perone phalange radius rotule sacrum sternum tarse temporal tibia xiphoide
bentley bugatti cadillac chrysler corvette ferrari fiat ford jaguar lada maserati mazda nissan niva peugeot pontiac porsche renault rolls rover royce simca skoda venturi volvo"
if [ $# -gt 0 ]; then HOSTS="$*"; else HOSTS=$ALL; fi
TMP=$(mktemp -d)

# What runs on each machine (sent on stdin, so no quoting problems). One output line, fields split by |
cat > $TMP/remote.sh << EOF
DAYS=$DAYS
EOF
cat >> $TMP/remote.sh << 'EOF'
ME=$(id -un)
g=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
gpu_users=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d " "); [ -n "$u" ] && [ "$u" != "$ME" ] && gpu_users="$gpu_users $u"
done
gpu_users=$(echo $gpu_users | tr " " "\n" | sort -u | tr "\n" " ")
free=$(df -BG --output=avail /Data 2>/dev/null | tail -1 | tr -dc 0-9)
env=no; [ -x /Data/$ME/envs/hack/bin/python ] && env=yes
sft=no; [ -d /Data/$ME/sft_run1/Qwen3.5-2B-sft1-ep2 ] && sft=yes
# Logins by other users in the last DAYS days: "user YYYY-MM-DD HH weekday(1-7)"
logins=$(last --time-format iso -w -s -${DAYS}days 2>/dev/null | awk -v me="$ME" '
  $1 != "" && $1 != "reboot" && $1 != "shutdown" && $1 != "wtmp" && $1 != me {
    if (match($0, /[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]/))
      print $1, substr($0, RSTART, 10), substr($0, RSTART + 11, 2) }')
if [ -n "$logins" ]; then
  stats=$(echo "$logins" | while read u d h; do echo "$u $d $h $(date -d "$d" +%u)"; done | awk '
    { n++; users[$1] = 1; days[$2] = 1
      night = ($3 >= 18 || $3 < 8 || $4 >= 6); if (night) ours++
      if ($2 " " $3 > last) last = $2 " " $3 "h" }
    END { nu = 0; for (k in users) nu++; nd = 0; for (k in days) nd++
          printf "%d|%d|%d|%d|%s", n, nu, nd, ours, last }')
else
  last_ok=$(last -n 1 2>/dev/null | head -1)
  if [ -n "$last_ok" ]; then stats="0|0|0|0|-"; else stats="?|?|?|?|no records"; fi
fi
now_users=$(who 2>/dev/null | awk -v me="$ME" '$1 != me {print $1}' | sort -u | tr "\n" " ")
load=$(awk '{print $3}' /proc/loadavg 2>/dev/null)
echo "$g|$gpu_users|$free|$env|$sft|$stats|$now_users|$load"
EOF

probe() {
  h=$1
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$h" bash -s < $TMP/remote.sh 2>/dev/null | tail -1)
  if [ -z "$out" ]; then echo "UNREACHABLE $h" > $TMP/$h.out; return; fi
  IFS='|' read g gpu_users free env sft n nu nd ours last now load <<< "$out"
  gpu_users=$(echo $gpu_users); now=$(echo $now)
  if [ -z "$g" ]; then echo "NOGPU $h" > $TMP/$h.out; return; fi
  IFS=',' read name used total <<< "$g"
  used=$(echo $used | tr -dc 0-9); total=$(echo $total | tr -dc 0-9)
  fv=$(( (total - used) / 1024 ))
  st=MATCH
  [ "$fv" -lt "$MIN_FREE_GB" ] && st=no_vram
  [ "${free:-0}" -lt "$MIN_DATA_GB" ] && st=$([ $st = MATCH ] && echo no_data || echo "$st,no_data")
  # sort key: sessions in our hours, then all sessions (fewest first)
  printf "%05d %05d|%-8s %-10s | %-14s | VRAM free %2s/%2s GiB | /Data %4sG | env %-3s sft %-3s | %s days: %3s sessions, %2s users, %2s days, %3s in our hours, last %-13s | now: GPU %s; logged in %s; load %s\n" \
    "${ours//\?/99999}" "${n//\?/99999}" "$st" "$h" "$(echo $name | sed 's/NVIDIA GeForce //; s/NVIDIA //' | cut -c1-14)" \
    "$fv" "$((total / 1024))" "${free:-?}" "$env" "$sft" "$DAYS" "$n" "$nu" "$nd" "$ours" "$last" \
    "${gpu_users:-free}" "${now:-nobody}" "${load:-?}" > $TMP/$h.out
}
n=0
for h in $HOSTS; do
  probe $h &
  n=$((n + 1)); [ $((n % 25)) = 0 ] && wait
done
wait
echo "== MATCH: >= ${MIN_FREE_GB} GiB free VRAM and >= ${MIN_DATA_GB} GB free on /Data now; least used first"
echo "   ('in our hours' = logins on weekdays 18:00-08:00 or at weekends, by other users, last $DAYS days)"
grep -h "|MATCH" $TMP/*.out 2>/dev/null | sort | cut -d'|' -f2- || true
[ -z "$(grep -l '|MATCH' $TMP/*.out 2>/dev/null)" ] && echo "   none"
echo
echo "== GPU machines that do not match now (GPU busy or /Data full), least used first:"
grep -h "|no_" $TMP/*.out 2>/dev/null | sort | cut -d'|' -f2- | head -40
echo
echo "== summary of $n machines: $(grep -l '|MATCH' $TMP/*.out 2>/dev/null | wc -l) match, $(grep -l '|no_' $TMP/*.out 2>/dev/null | wc -l) busy or full, $(grep -l '^NOGPU' $TMP/*.out 2>/dev/null | wc -l) without NVIDIA GPU, $(grep -l '^UNREACHABLE' $TMP/*.out 2>/dev/null | wc -l) unreachable"
rm -rf $TMP
