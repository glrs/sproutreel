#!/bin/bash
# Opens the app as a double-click would, and checks that it stays, opens again and quits.
set -euo pipefail
program="$1/Contents/MacOS/sproutreel"

fail() { echo "$1"; exit 1; }

open "$1"
sleep 20
pid=$(pgrep -f "$program") || fail "the app is not running"
port=$(lsof -a -p "$pid" -iTCP -sTCP:LISTEN -Fn | sed -n 's/^n127.0.0.1://p')
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/")" = 403 ] ||
  fail "the app's server does not answer"
screencapture -x page.png || true

open "$1"
sleep 3
[ "$(pgrep -f "$program")" = "$pid" ] || fail "opening it again started a second one"

osascript -l JavaScript -e "ObjC.import('AppKit');
  \$.NSRunningApplication.runningApplicationWithProcessIdentifier($pid).terminate"
for _ in $(seq 20); do
  pgrep -f "$program" > /dev/null || { echo "app: ok"; exit 0; }
  sleep 0.5
done
fail "the app does not quit"
