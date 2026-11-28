#!/usr/bin/env bash
# Install hworker CLI helpers into ~/.local/bin and the cloud-init template into
# ~/.config/hworker/.
#
# Does NOT create secrets. After running, you must still:
#   1. Put a Hetzner API token at ~/hcloud.env (one line, bare token)
#   2. Put a Tailscale ephemeral reusable auth key at ~/.config/hworker/tailscale.env
#      as:  TS_AUTH_KEY=tskey-auth-...
#   3. Upload an SSH key to Hetzner (name: research-worker) whose private counterpart
#      lives at ~/.ssh/hcloud_worker_ed25519
#   4. Create a Hetzner firewall named worker-no-public with zero inbound rules
#
# The skill (.agents/skills/hworker/SKILL.md) explains what each of those are and why.
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$HOME/.local/bin" "$HOME/.config/hworker"
chmod 700 "$HOME/.config/hworker"

for bin in hworker-create hworker-destroy hworker-list hworker-ssh hworker-sync; do
  install -m 0755 "$SRC/$bin" "$HOME/.local/bin/$bin"
done

install -m 0644 "$SRC/worker-cloud-init.yaml.tmpl" "$HOME/.config/hworker/"

echo "installed hworker helpers:"
ls -la "$HOME/.local/bin/hworker-"*
echo
echo "cloud-init template:"
ls -la "$HOME/.config/hworker/worker-cloud-init.yaml.tmpl"
echo
echo "secrets you still need to provide:"
for f in ~/hcloud.env ~/.config/hworker/tailscale.env ~/.ssh/hcloud_worker_ed25519; do
  if [ -e "$f" ]; then printf "  [ ok ] %s\n" "$f"
  else                 printf "  [MISS] %s\n" "$f"
  fi
done
