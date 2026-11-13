#!/usr/bin/env bash
# Start Claude Code inside a detached tmux session with Remote Control enabled.
# Used by claude-tmux.service at boot; safe to run by hand, does nothing if the
# tmux session already exists. Attach with:  tmux attach -t claude
set -u

SESSION="${CLAUDE_TMUX_SESSION:-claude}"          # tmux session name
DIR="${CLAUDE_PROJECT_DIR:-/home/batu/fruitqc}"    # project folder Claude starts in
RC_NAME="${CLAUDE_RC_NAME:-pi-fruitqc}"            # name shown in the Claude app
WAIT_NET="${CLAUDE_WAIT_NET:-90}"                  # seconds to wait for DNS

export HOME="${HOME:-/home/batu}"
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists; nothing to do"
    exit 0
fi

if ! command -v claude >/dev/null; then
    echo "claude not found in PATH ($PATH)" >&2
    exit 1
fi

# Remote Control needs the network: wait until a DNS lookup works.
for _ in $(seq 1 "$WAIT_NET"); do
    getent hosts api.anthropic.com >/dev/null 2>&1 && break
    sleep 1
done

# "; exec bash" keeps the tmux window open if Claude exits, so the error stays readable.
tmux new-session -d -s "$SESSION" -c "$DIR" \
    "claude --remote-control '$RC_NAME'; echo 'claude exited (code '\$?')'; exec bash"
echo "started tmux session '$SESSION' in $DIR (Remote Control name: $RC_NAME)"
