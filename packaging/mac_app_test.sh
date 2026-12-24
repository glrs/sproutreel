#!/bin/bash
# Opens the app as a double-click would, and checks that it stays, opens again and quits.
set -euo pipefail
program="$1/Contents/MacOS/sproutreel"

fail() {
  echo "$1"
  ps -ax -o pid,etime,command | grep -i "[s]proutreel" || true
  sample "$(pgrep -nf "$program")" 1 2> /dev/null | head -60 || true
  exit 1
}

open "$1"
port=
for _ in $(seq 40); do
  sleep 0.5
  pid=$(pgrep -f "$program") || continue
  port=$(lsof -nP -a -p "$pid" -iTCP -sTCP:LISTEN -Fn | sed -n 's/^n127.0.0.1://p') || true
  [ -z "$port" ] || break
done
[ -n "$port" ] || fail "the app is not running, or its server is not"
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/")" = 403 ] ||
  fail "the app's server does not answer"
sleep 10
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
