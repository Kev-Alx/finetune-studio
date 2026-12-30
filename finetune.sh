#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
runtime=${TUNE_RUNTIME:-"$root/.runtime/local"}
port=${TUNE_PORT:-8888}
if [ -x "$root/.venv/bin/python" ]; then
    PATH="$root/.venv/bin:$PATH"
    export PATH
fi
python=${TUNE_PYTHON:-python3}
pidfile="$runtime/launcher.pid"

umask 077
mkdir -p "$runtime"
exec 9>"$runtime/launcher.lock"
flock 9

process_start() {
    awk '{ sub(/^.*[)] /, ""); if ($1 != "Z") print $20 }' "/proc/$1/stat" 2>/dev/null
}

running() {
    [ -s "$pidfile" ] && read -r pid started active_port < "$pidfile" || return 1
    case "$pid" in ''|*[!0-9]*) return 1 ;; esac
    [ "$pid" -gt 1 ] && [ -n "$started" ] && [ "$(process_start "$pid")" = "$started" ]
}

show_address() {
    printf 'Finetune Studio is running at http://localhost:%s\n' "$active_port"
    if [ -s "$runtime/preview-password" ]; then
        printf 'Preview username: finetune\nPreview password file: %s\n' "$runtime/preview-password"
    fi
}

case "${1:-start}" in
    start)
        if running; then
            show_address
            exit 0
        fi
        npm --prefix "$root/web" run build
        pid=$("$python" - "$runtime/launcher.log" "$root/scripts/dev.py" --preview --device "${TUNE_DEVICE:-auto}" \
            --web-host "${TUNE_WEB_HOST:-0.0.0.0}" --web-port "$port" --api-port "${TUNE_API_PORT:-8001}" \
            --runtime "$runtime" 9>&- <<'PY'
import subprocess
import sys

with open(sys.argv[1], "ab") as log:
    process = subprocess.Popen([sys.executable, *sys.argv[2:]], stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(process.pid)
PY
        )
        printf '%s %s %s\n' "$pid" "$(process_start "$pid")" "$port" > "$pidfile"
        elapsed=0
        while running && [ "$elapsed" -lt 50 ]; do
            if [ -r "$runtime/ready" ] && [ "$(cat "$runtime/ready")" = "$pid" ]; then
                show_address
                exit 0
            fi
            sleep 1
            elapsed=$((elapsed + 1))
        done
        if running; then kill -TERM "$pid"; fi
        printf 'Finetune Studio did not start. See %s/launcher.log\n' "$runtime" >&2
        exit 1
        ;;
    stop)
        if running; then
            kill -TERM "$pid"
            elapsed=0
            while running && [ "$elapsed" -lt 40 ]; do
                sleep 1
                elapsed=$((elapsed + 1))
            done
            if running; then
                printf 'Finetune Studio is still stopping. See %s/launcher.log\n' "$runtime" >&2
                exit 1
            fi
        fi
        rm -f "$pidfile"
        printf 'Finetune Studio is stopped.\n'
        ;;
    status)
        if running; then
            show_address
        else
            printf 'Finetune Studio is stopped.\n'
            exit 1
        fi
        ;;
    *)
        printf 'Usage: %s [start|stop|status]\n' "$0" >&2
        exit 2
        ;;
esac
