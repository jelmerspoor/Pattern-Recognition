#!/usr/bin/env bash
# Usage: source env.sh   (creates/activates .venv, reinstalls only if requirements.txt changed)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -d "$DIR/.venv" ] || python3 -m venv "$DIR/.venv"
source "$DIR/.venv/bin/activate"
STAMP="$DIR/.venv/.req.sha"
NEW="$(sha256sum "$DIR/requirements.txt" | cut -d' ' -f1)"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$NEW" ]; then
  pip install -U pip && pip install -r "$DIR/requirements.txt" && echo "$NEW" > "$STAMP"
fi
