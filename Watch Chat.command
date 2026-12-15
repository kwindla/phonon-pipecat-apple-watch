#!/bin/bash
# Finder launcher for the already-installed Phonon Chat development build.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
config="$HOME/.config/phonon-watch/connection"
if [[ -f "$config" ]]; then
    while IFS='=' read -r name value || [[ -n "$name" ]]; do
        case "$name" in
            PHONON_WATCH_BUNDLE_ID|PHONON_ASR_HOST|PHONON_ASR_PORT|PHONON_LLM_HOST|PHONON_LLM_PORT|PHONON_LLM_MODEL|PHONON_LLM_ALIAS|PHONON_LLM_ROOT)
                export "$name=$value" ;;
            ""|"#"*) ;;
            *) echo "Unexpected setting in connection file"; exit 1 ;;
        esac
    done < "$config"
fi
: "${PHONON_WATCH_BUNDLE_ID:?See README.md for Watch configuration}"
: "${PHONON_ASR_HOST:?Set the ASR SSH alias as described in README.md}"
: "${PHONON_LLM_HOST:?Set the LLM SSH alias as described in README.md}"
version=$(awk -F'"' '/CURRENT_PROJECT_VERSION:/ {print $2}' pushpull/project.yml)
[[ $version =~ ^[0-9]+$ ]] || exit 1
run=
cleanup() {
    if [[ -n ${run:-} ]]; then
        rm -f "$run/devices.json" "$run/apps.json" "$run/connect.log"
        rmdir "$run" 2>/dev/null || true
    fi
}
trap cleanup EXIT
py=.build/direct/venv/bin/python
dir=.build/push
case "${1:-}" in
    --baseline|--check) mode=baseline ;;
    --compare) mode=compare ;;
    --stream) mode=stream ;;
    ""|--duplex) mode=stream ;;
    --warm) mode=warm ;;
    *) echo "Usage: Watch Chat.command [--baseline|--check|--compare|--stream|--warm|--duplex]"; exit 2 ;;
esac
test -x "$py" && command -v jq >/dev/null && command -v ngrok >/dev/null || {
    echo "Missing the project Python environment, jq or ngrok. See README.md."
    exit 1
}
mkdir -p "$dir"
if [[ ${1:-} != --check ]]; then
    # Hold the lock in the shell across launches. Never replace another launcher.
    exec 9>"$dir/chat.lock"
    "$py" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' 2>/dev/null || {
        echo "Watch Chat is already open. Use its existing Terminal window."
        exit 1
    }
fi
while true; do
    run=$(mktemp -d "$dir/trial.XXXXXXXX")
    echo "Keep the Watch awake and unlocked near this Mac."
    xcrun devicectl list devices --timeout 10 --json-output "$run/devices.json" >"$run/connect.log" 2>&1
    watch=$(jq -er '[.result.devices[] | select(.hardwareProperties.platform == "watchOS"
        and .connectionProperties.pairingState == "paired"
        and .deviceProperties.developerModeStatus == "enabled") | .hardwareProperties.udid]
        | if length == 1 then .[0] else empty end' "$run/devices.json") || {
        echo "Expected one paired developer Watch. Check Xcode device pairing."
        exit 1
    }
    xcrun devicectl device info apps --device "$watch" --timeout 35 --json-output "$run/apps.json" >>"$run/connect.log" 2>&1 || {
        echo "Could not connect to the Watch. Wake it and reopen this shortcut."
        exit 1
    }
    jq -e --arg version "$version" --arg id "$PHONON_WATCH_BUNDLE_ID" '.result.apps[] | select(.bundleIdentifier == $id and .name == "Phonon Chat" and .bundleVersion == $version)' "$run/apps.json" >/dev/null || {
        echo "Install the matching Phonon Chat build first."
        exit 1
    }
    rm -f "$run/devices.json" "$run/apps.json" "$run/connect.log"
    if [[ ${1:-} == --check ]]; then
        "$py" - <<'PY'
import asyncio
from pushpull.agent import recognition
from callcheck.phonellm import backend

async def check():
    async with recognition(None, nemotron="en-cuda"), backend(True):
        print("Phonon Chat installed. Both GPU services are available.")

asyncio.run(check())
PY
        exit
    fi
    set_args=(--transport "$mode" --sessions 0)
    if [[ ${1:---duplex} == --duplex ]]; then
        set_args+=(--duplex)
        echo "Speak during a reply to interrupt it. The mic stays active until you end the foreground conversation."
    fi
    echo "Upload mode is $mode."
    echo "Leave this window open for repeated Watch conversations. Control-C disconnects the Watch."
    cleanup
    if ! "$py" -u -m pushpull.runner device "$watch" --ngrok --phonellm --nemotron en-cuda "${set_args[@]}" 2>/dev/null |
        jq --unbuffered -r '
        if .case == "launched" then "Tap Start conversation on the Watch. Wait for Listening."
        elif .case == "upload-open" then "Turn \(.turn) upload opened."
        elif .case == "started" then "Conversation \(.conversation) started."
        elif .case == "expired" then "Conversation expired. Tap Start conversation again on the Watch."
        elif .case == "done" and .stopCause then "Session ended on turn \(.stopTurn) · \(.stopCause) · \(.confirmed) replies played."
        elif .case == "done" then "Session ended. Replies played: \(.confirmed)."
        elif .interrupted == true then "Turn \(.turn) interrupted by speech."
        elif .durationMS then "Turn \(.turn) played · \(["baseline","warm","stream"][.transport]) · \(.displayedResponseMS) ms"
        else empty end'; then
        echo "The session stopped. Check Watch connectivity and the GPU services."

    fi
    if [[ ! -t 0 ]]; then exit; fi
    read -r -p "Press Return to reconnect the Watch or type q to quit. " again || exit 0
    [[ -z "$again" ]] || exit 0
done
