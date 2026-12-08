#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
read -r IP PORT < <(python3 -c "import json; d = json.load(open('$HERE/.pod.json'))['ssh']; print(d['ip'], d['port'])")
SSH_OPTS=(-p "$PORT" -i "$HOME/.ssh/runpod_a_nlp" -o StrictHostKeyChecking=accept-new
          -o UserKnownHostsFile="$HERE/.known_hosts" -o ServerAliveInterval=30 -o ConnectTimeout=20)
REMOTE=/workspace/lab-1
ENV="export PATH=\$HOME/.local/bin:\$PATH HF_HOME=/workspace/hf PYTHONUNBUFFERED=1"

case "$1" in
  push)
    rsync -az --info=stats1 -e "ssh ${SSH_OPTS[*]}" \
      --exclude .venv --exclude results --exclude checkpoints --exclude runs \
      --exclude 'data/raw/malyuk*' --exclude 'data/raw/flores*' --exclude __pycache__ --exclude 'remote/.pod.json' --exclude 'remote/.known_hosts' \
      "$ROOT/" "root@$IP:$REMOTE/" ;;
  pull)
    rsync -az --info=stats1 -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/results/" "$ROOT/results/"
    rsync -az -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/runs/" "$ROOT/runs/" || true
    rsync -az -e "ssh ${SSH_OPTS[*]}" "root@$IP:$REMOTE/checkpoints/" "$ROOT/checkpoints/" || true ;;
  run)
    shift; ssh "${SSH_OPTS[@]}" "root@$IP" "$ENV; cd $REMOTE && $*" ;;
  bg)
    name=$2; shift 2
    ssh "${SSH_OPTS[@]}" "root@$IP" "$ENV; cd $REMOTE && mkdir -p runs && setsid nohup bash -c '$*' > runs/$name.log 2>&1 < /dev/null & echo started $name" ;;
  log)
    ssh "${SSH_OPTS[@]}" "root@$IP" "tail -n ${3:-20} $REMOTE/runs/$2.log" ;;
  *) echo "unknown command $1"; exit 1 ;;
esac
