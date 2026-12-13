#!/bin/bash
# Headless Chrome (Windows, real GPU) against the dev server; prints that session's telemetry.
# usage: ./chrome_test.sh "<query string>" [seconds]
Q=$1; SECS=${2:-60}
WINUSER=${WINUSER:-$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r')}   # Windows user (dev server side)
TEL=/mnt/c/Users/$WINUSER/kairos-app/app/telemetry.jsonl
PROFILE="C:\\Users\\$WINUSER\\kairos-chrome-test"
before=$(wc -l < "$TEL" 2>/dev/null || echo 0)
"/mnt/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --enable-unsafe-webgpu --ignore-certificate-errors \
  --autoplay-policy=no-user-gesture-required --use-fake-ui-for-media-stream --user-data-dir="$PROFILE" \
  "${BASE:-https://localhost:5173}/${PAGE:-}?$Q" > /dev/null 2>&1 &
sleep "$SECS"
powershell.exe -NoProfile -c "Get-CimInstance Win32_Process -Filter \"name='chrome.exe'\" | Where-Object { \$_.CommandLine -like '*kairos-chrome-test*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
wait 2>/dev/null
tail -n +"$((before + 1))" "$TEL" | python3 -c "
import json,sys
for l in sys.stdin:
  e=json.loads(l)
  if e['ev'] in ('setting','session'): continue
  if e['ev']=='ready': e['info']=str(e.get('info'))[:60]
  print({k:v for k,v in e.items() if k not in ('ip','rx','session')})"
