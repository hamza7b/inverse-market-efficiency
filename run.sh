#!/bin/sh
# Run any script from the repo root, e.g.  ./run.sh sim/sim_eval.py lab
cd "$(dirname "$0")" || exit 1
P=inverse_experimental_markets-main
PYTHONPATH="$P:$P/scripts:sim:lab:kalshi:polymarket" exec "${PY:-python}" "$@"
