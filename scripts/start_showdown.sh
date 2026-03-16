#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHOWDOWN_DIR="$ROOT_DIR/showdown_server/pokemon-showdown"

if [ ! -d "$SHOWDOWN_DIR" ]; then
  echo "Pokemon Showdown repository not found at: $SHOWDOWN_DIR"
  echo "Clone it first with:"
  echo "  git clone https://github.com/smogon/pokemon-showdown.git $SHOWDOWN_DIR"
  exit 1
fi

cd "$SHOWDOWN_DIR"
node pokemon-showdown start --no-security

