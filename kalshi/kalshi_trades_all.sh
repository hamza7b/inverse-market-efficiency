#!/bin/zsh
# Download trades for every finished recorded market; rerun to retry rate-limit failures.
cd "${0:A:h:h}" || exit 1   # repo root
for i in 1 2 3 4 5; do
  ~/venvs/inverse-markets/bin/python -u kalshi/kalshi_trades.py --workers 3 >> kalshi_trades_dl.log 2>&1
  n=$(tail -n 400 kalshi_trades_dl.log | grep -c FAILED)
  [ "$n" -eq 0 ] && break
  sleep 30
done
echo "ALL DONE $(date -u)" >> kalshi_trades_dl.log
