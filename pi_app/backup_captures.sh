#!/usr/bin/env bash
# Back up pi_app/captures/ (the field dataset) to the GitHub branch `pi-data`.
#
# Layout on pi-data (repo root of that branch): captures/session_log.csv, captures/all/..., captures/<fruit>_<quality>/...
# Uses a separate git worktree (~/fruitqc-data) so the app's checkout on `main` is never touched.
# Only copies INTO the backup; never deletes or changes anything in pi_app/captures/.
# Commits only when something changed; pushes with the git credentials stored on the Pi.
#
# Run by hand:  ~/fruitqc/pi_app/backup_captures.sh
# Daily:        fruitqc-backup.timer (23:30), see CLAUDE.md §7.
# Env overrides: FRUITQC_REPO, FRUITQC_DATA_WORKTREE, FRUITQC_DATA_BRANCH
set -euo pipefail

REPO="${FRUITQC_REPO:-/home/batu/fruitqc}"
WT="${FRUITQC_DATA_WORKTREE:-/home/batu/fruitqc-data}"
BRANCH="${FRUITQC_DATA_BRANCH:-pi-data}"
SRC="$REPO/pi_app/captures"

export GIT_AUTHOR_NAME="fruitqc-pi" GIT_AUTHOR_EMAIL="fruitqc-pi@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
export GIT_TERMINAL_PROMPT=0   # never wait for a password (no TTY under systemd)

log() { echo "[backup $(date '+%F %T')] $*"; }

[ -d "$SRC" ] || { log "no $SRC, nothing to back up"; exit 0; }

# one run at a time
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/fruitqc-backup.lock"
flock -n 9 || { log "another backup is running"; exit 0; }

cd "$REPO"

# 1. make sure the branch exists locally (from origin, or as a new empty orphan branch)
if git fetch -q origin "$BRANCH" 2>/dev/null; then
    if git show-ref -q --verify "refs/heads/$BRANCH"; then
        :   # local branch exists; fast-forwarded below inside the worktree
    else
        git branch -q "$BRANCH" FETCH_HEAD
    fi
elif ! git show-ref -q --verify "refs/heads/$BRANCH"; then
    log "creating new orphan branch $BRANCH"
    empty_tree=$(git hash-object -t tree /dev/null)
    root=$(git commit-tree "$empty_tree" -m "pi-data: field captures from the Pi (backup branch)")
    git branch -q "$BRANCH" "$root"
fi

# 2. the worktree
if [ ! -e "$WT/.git" ]; then
    git worktree prune
    git worktree add -q "$WT" "$BRANCH"
fi
cd "$WT"
if git rev-parse -q --verify "origin/$BRANCH" >/dev/null; then
    git merge -q --ff-only "origin/$BRANCH" 2>/dev/null || log "warning: local $BRANCH has diverged from origin; pushing may fail"
fi

# 3. copy (no --delete: the backup only ever grows)
mkdir -p captures
rsync -a "$SRC"/ captures/

# the paper's field set (paper mode of the dashboard), same rule: copy only, never delete
if [ -d "$REPO/pi_app/captures_paper" ]; then
    mkdir -p captures_paper
    rsync -a "$REPO/pi_app/captures_paper"/ captures_paper/
    git add -A captures_paper
fi

git add -A captures
if git diff --cached --quiet; then
    log "no changes"
else
    rows=0
    [ -f captures/session_log.csv ] && rows=$(( $(wc -l < captures/session_log.csv) - 1 ))
    git commit -q -m "captures backup $(date '+%F %H:%M') ($rows rows)"
    log "committed $(git rev-parse --short HEAD) ($rows rows)"
fi

# 4. push (also retries an earlier commit whose push failed)
if [ "$(git rev-parse HEAD)" != "$(git rev-parse -q --verify "origin/$BRANCH" 2>/dev/null || echo none)" ]; then
    git push -q origin "$BRANCH"
    git fetch -q origin "$BRANCH"
    log "pushed $BRANCH $(git rev-parse --short HEAD)"
else
    log "origin/$BRANCH already up to date"
fi
