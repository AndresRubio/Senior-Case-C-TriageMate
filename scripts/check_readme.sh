#!/usr/bin/env bash
# Checks that the README's commands work on a fresh copy of the repository.
#
# Clones the last commit into a temporary folder and runs, in order: the
# setup, the three predict forms on a small invented ticket file, the test
# suite with the pack tests switched off, and the local web app's health
# check. It stops the server it started and removes the folder at the end.
# Changes that are not committed are not checked.
#
# Usage: scripts/check_readme.sh
# The web app is started on port 8000, as in the README. Set
# CHECK_README_PORT to use another port when 8000 is taken.
set -euo pipefail

repository=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
port=${CHECK_README_PORT:-8000}
work=$(mktemp -d)
server=""

cleanup() {
    if [ -n "$server" ] && kill -0 "$server" 2>/dev/null; then
        kill "$server"
        wait "$server" 2>/dev/null || true
    fi
    rm -rf "$work"
}
trap cleanup EXIT

step() { printf '\n== %s\n' "$1"; }

expect_rows() {  # expect_rows <file> <data rows>
    local lines
    lines=$(wc -l < "$1")
    if [ "$lines" -ne $(($2 + 1)) ]; then
        echo "expected $2 data rows in $1, found $((lines - 1))" >&2
        exit 1
    fi
}

step "Clone into $work/triagemate"
git clone --quiet "$repository" "$work/triagemate"

cat > "$work/tickets.csv" <<'CSV'
ticket_id,description,product_line,error_code,country
SR-900001,Lila Tür schließt seit Montag nur halb,Glide S,E301,DE
SR-900002,Lilac door will not lock after closing time,Swing Pro,E601,UK
SR-900003,Customer asks for a copy of the lilac invoice,,,NL
CSV
cp "$work/tickets.csv" "$work/more.csv"

step "Setup: uv sync"
cd "$work/triagemate"
uv sync

step "Predict from this folder, two files, default output folder"
uv run --offline triagemate predict ../tickets.csv ../more.csv
expect_rows results/tickets.predictions.csv 3
expect_rows results/more.details.csv 3

step "Predict from the folder above, with --out-dir"
cd "$work"
uv run --project triagemate --offline triagemate predict tickets.csv --out-dir results
expect_rows results/tickets.predictions.csv 3

step "Predict with --max-parts and --profile onsite"
cd "$work/triagemate"
uv run --offline triagemate predict ../tickets.csv --out-dir ../options --max-parts 5 --profile onsite
expect_rows ../options/tickets.details.csv 3

step "Tests, with the pack tests switched off"
TRIAGEMATE_SKIP_PACK_TESTS=1 uv run pytest -q

step "Local web app: health check on port $port"
if curl --silent --output /dev/null "http://127.0.0.1:$port/health"; then
    echo "port $port already answers; set CHECK_README_PORT to a free port" >&2
    exit 1
fi
APP_ENV=local TRIAGEMATE_DEV_USER=dev uv run gunicorn --bind "127.0.0.1:$port" \
    --no-control-socket 'triagemate.adapters.web:create_app()' &
server=$!
answer=""
for _ in $(seq 1 30); do
    answer=$(curl --silent "http://127.0.0.1:$port/health" || true)
    if [ -n "$answer" ]; then break; fi
    sleep 1
done
if [ "$(printf '%s' "$answer" | tr -d ' \n')" != '{"status":"ok"}' ]; then
    echo "health check failed, got: ${answer:-no answer}" >&2
    exit 1
fi
echo "health check answered: $answer"
kill "$server"
wait "$server" 2>/dev/null || true
server=""
if curl --silent --output /dev/null "http://127.0.0.1:$port/health"; then
    echo "the server on port $port is still answering after it was stopped" >&2
    exit 1
fi

step "All README commands worked"
