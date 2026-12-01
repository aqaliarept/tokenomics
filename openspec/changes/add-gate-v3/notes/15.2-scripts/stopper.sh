#!/bin/bash
# stopper.sh IP DEADLINE_EPOCH LOG — the director's lowered stop (37 vCPU-h, 2026-12-01): at the deadline, if the job has
# not written job.exit, stop its whole process group on the worker (TERM, then KILL after 60 s; the pre-screen and the
# screen append each row as it lands, so a rerun on the same --out-dir resumes), then write job.exit (exit_code 9,
# step stop_37) so the watchdog pulls and deletes the worker. Started detached on the research VM.
IP=$1 DEADLINE=$2 LOG=$3
SSHO=(-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15)
R=/srv/research/tokenomics/runs/gv152
echo "$(date -u +%FT%TZ) stopper armed for $(date -u -d @$DEADLINE +%FT%TZ)" >> $LOG
while [ $(date +%s) -lt $DEADLINE ]; do
  timeout 30 ssh -n "${SSHO[@]}" root@$IP "test -f $R/job.exit" && { echo "$(date -u +%FT%TZ) job finished before the deadline" >> $LOG; exit 0; }
  sleep 30
done
timeout 120 ssh -n "${SSHO[@]}" root@$IP "test -f $R/job.exit && exit 0
pg=\$(ps -eo pgid,args | awk '\$2==\"bash\" && \$3==\"/root/gv152/job.sh\" {print \$1}' | head -1)
[ -n \"\$pg\" ] && kill -TERM -- -\$pg; sleep 60; [ -n \"\$pg\" ] && kill -KILL -- -\$pg 2>/dev/null
echo \"STOP_37 \$(date -u +%FT%TZ) \$(date +%s)\" >> $R/stamps
python3 -c \"import json,os,socket,time; d='$R'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': 9, 'step': 'stop_37', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))\"" >> $LOG 2>&1
echo "$(date -u +%FT%TZ) stopped at the 37 vCPU-h deadline" >> $LOG
