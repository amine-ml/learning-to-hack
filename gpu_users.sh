#!/bin/bash
# gpu_users.sh - 2026-12-05. Who uses how much GPU memory right now, over every room machine (rooms 30-36).
# Read-only: asks each machine over ssh (no password prompt, 5 s timeout, 25 at a time) which processes use
# its GPU, and who owns them. Takes about a minute.
#   bash gpu_users.sh                  # every user: total GPU memory and on how many machines
#   bash gpu_users.sh some.user        # one user: machine by machine, then the total
# Limits: a snapshot at this moment (run it again later to see if it lasts); machines that are off, have
# no NVIDIA GPU or refuse ssh are counted as unreachable/empty; GPU memory, not GPU compute load.
ALL="allemagne angleterre autriche belgique espagne finlande france groenland hollande hongrie irlande islande lituanie malte monaco pologne portugal roumanie suede
albatros autruche bengali coucou dindon epervier faisan gelinotte hibou harpie jabiru kamiche linotte loriol mouette nandou ombrette perdrix quetzal quiscale rouloul sitelle traquet urabu verdier
aerides barlia calanthe diuris encyclia epipactis gennaria habenaria isotria ipsea liparis lycaste malaxis neotinea oncidium ophrys orchis pleione pogonia serapias telipogon vanda vanilla xylobium zeuxine
ain allier ardennes carmor charente cher creuse dordogne doubs essonne finistere gironde indre jura landes loire manche marne mayenne morbihan moselle saone somme vendee vosges
ablette anchois anguille barbeau barbue baudroie brochet carrelet gardon gymnote labre lieu lotte mulet murene piranha raie requin rouget roussette saumon silure sole thon truite
acromion apophyse astragale atlas axis coccyx cote cubitus cuboide femur frontal humerus malleole metacarpe parietal perone phalange radius rotule sacrum sternum tarse temporal tibia xiphoide
bentley bugatti cadillac chrysler corvette ferrari fiat ford jaguar lada maserati mazda nissan niva peugeot pontiac porsche renault rolls rover royce simca skoda venturi volvo"
WHO=${1:-}
TMP=$(mktemp -d)
probe() {
  ssh -n -o BatchMode=yes -o ConnectTimeout=5 $1 \
    'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
     while IFS=", " read p m; do echo "$(ps -o user= -p $p 2>/dev/null | tr -d " ") $m"; done' \
    2>/dev/null | awk -v h=$1 'NF==2 {print h, $1, $2}' > $TMP/$1
}
n=0
for h in $ALL; do probe $h & n=$((n + 1)); [ $((n % 25)) = 0 ] && wait; done
wait
cat $TMP/* > $TMP/all.txt
if [ -n "$WHO" ]; then
  awk -v u="$WHO" '$2==u {s[$1]+=$3} END {for (h in s) printf "%-12s %6.1f GiB\n", h, s[h]/1024}' $TMP/all.txt | sort -k2 -rn
  awk -v u="$WHO" '$2==u {t+=$3; m[$1]=1} END {printf "TOTAL %s: %.1f GiB on %d machine(s)\n", u, t/1024, length(m)}' $TMP/all.txt
else
  awk '{s[$2]+=$3; if (!(($2" "$1) in seen)) {seen[$2" "$1]=1; k[$2]++}} END {for (u in s) printf "%-26s %6.1f GiB  on %d machine(s)\n", u, s[u]/1024, k[u]}' $TMP/all.txt | sort -k2 -rn
fi
echo "($n machines asked; $(grep -c . $TMP/all.txt) GPU processes found)"
rm -rf $TMP
