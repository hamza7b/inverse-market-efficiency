#!/bin/zsh
# Keep kalshi_recorder.py running: restart it 10 s after any crash or kill.
# A clean stop (kill -INT on the recorder, exit code 0) also ends this loop.
# Start:  nohup caffeinate -is zsh kalshi/kalshi_keepalive.sh >/dev/null 2>&1 &
# Stop:   kill $(cat kalshi_record_long.pid)   (clean stop, exit 0)
DIR="${0:A:h:h}"   # repo root
PY=~/venvs/inverse-markets/bin/python
while true; do
  if cd "$DIR" 2>/dev/null; then
    "$PY" -u kalshi/kalshi_recorder.py >> kalshi_record_long.log 2>&1 &
    pid=$!
    echo $pid > kalshi_record_long.pid
    wait $pid; code=$?
    [ $code -eq 0 ] && break
    echo "$(date -u) recorder exited with code $code, restarting in 10 s" >> kalshi_record_long.log
  fi
  sleep 10   # also waits here while the flash drive is unplugged
done
