#!/bin/bash
# sw_book.sh - 2026-12-14. Books machines for the StillWrong transfer evaluation and puts the chains on them, in one
# command from any room machine (shared home):
#   bash sw_book.sh N host1 host2 ...     # books the first N fit hosts for generation, plus rouget for judging
# 1. book_gpu.sh N hosts... (unchanged, 2026-12-11): a host is fit when it answers ssh, has our env on its /Data, a GPU
#    with >= 20 GiB free and nobody else's real job on it; booking = the gpu_h.sh holder + rearm_h.sh (survives the
#    cleanups). Hosts already holding count as booked.
# 2. on every host booked in step 1: adds the sw_gen.sh line to ~/crontab_saved_<host> (rearm_h.sh puts it in the
#    crontab within a minute, and back after every cleanup) and runs rearm_h.sh once so it starts now.
# 3. rouget: adds the sw_rejudge.sh line to ~/crontab_saved_rouget and runs rearm_h.sh there (rouget is not booked for
#    generation: its CPU is kept for judging; its GPU holder, already installed, keeps other users' GPU jobs, and the
#    CPU they use, off rouget).
# How many: one job takes about 4.3 h (2,394 targets x 32 answers), 14 jobs = about 60 GPU-hours; one night gives about
#   13 h per machine (18:00-07:55, minus 2 restarts after the cleanups), so 3 jobs per machine per night at best:
#   5 machines finish in one night only if nothing goes wrong; 7 leave a margin. Fewer machines also work: the queue
#   continues the next evening. Not carrelet (crashed 5 times on 11 Dec under GPU load).
# Stop one machine: ssh <host> "touch /Data/$USER/sw_gen.off" (its claimed job stays claimed: see sw_status.sh).
N=${1:?usage: bash sw_book.sh N host1 host2 ...}; shift
REPO_T='$HOME/Documents/PSC/Graph_expert/build_graph_dataset'
cd $HOME/Documents/PSC/Graph_expert/build_graph_dataset || exit 1
for f in book_gpu.sh rearm_h.sh gpu_h.sh sw_gen.sh sw_rejudge.sh sw_common.sh; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
OUT=$(bash book_gpu.sh $N "$@" | tee /dev/stderr)
BOOKED=$(echo "$OUT" | grep -E ": BOOKED|already holding" | cut -d: -f1)
enlist() {   # enlist HOST LINE
  local S=~/crontab_saved_$1
  [ -f $S ] && grep -qxF "$2" $S || echo "$2" >> $S
  r=$(timeout 90 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $1 "[ -f /Data/\$(id -un)/rearm.off ] && echo 'rearm.off PRESENT: remove it (rm /Data/\$(id -un)/rearm.off) or nothing restarts after a cleanup'; bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/rearm_h.sh; sleep 2; crontab -l 2>/dev/null | grep -c 'sw_'" 2>&1 | tail -2 | tr '\n' ' ')
  echo "$1: chain line in crontab_saved; now in its crontab: $r"
}
for h in $BOOKED; do enlist $h "* * * * * bash $REPO_T/sw_gen.sh"; done
enlist rouget "* * * * * bash $REPO_T/sw_rejudge.sh"
echo "== generation on: $(echo $BOOKED | tr '\n' ' ')  judging on: rouget.  Follow: bash sw_status.sh"
