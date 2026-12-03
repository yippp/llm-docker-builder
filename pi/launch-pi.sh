#!/bin/bash
set -euo pipefail

export PI_CODING_AGENT_DIR="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
if [[ ! -e "$PI_CODING_AGENT_DIR/settings.json" ]]; then
    (
        umask 077
        mkdir -p "$PI_CODING_AGENT_DIR"
        settings=$(mktemp "$PI_CODING_AGENT_DIR/.settings.XXXXXX")
        trap 'rm -f "$settings"' EXIT
        cp /opt/pi-agent/settings.json "$settings"
        if ! ln -T "$settings" "$PI_CODING_AGENT_DIR/settings.json" 2>/dev/null; then
            test -f "$PI_CODING_AGENT_DIR/settings.json"
        fi
    )
fi

exec /opt/pi-runtime/bin/pi "$@"
