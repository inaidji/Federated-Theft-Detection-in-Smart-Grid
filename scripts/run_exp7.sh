#!/bin/bash
# E7: FedDP-style voting-classifier baseline (RF + kNN + bagging), same protocol as E1.
cd "$(dirname "$0")/.."
if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  else PY=python; fi
fi
run() { f="results/exp7_baseline/$1.json"; [ -f "$f" ] && { echo "skip $1"; return; }; $PY -m fltheft.voting "${@:2}"; }
for s in 0 1 2; do
  run voting_fed_natural_s$s algo=voting_fed partition=natural seed=$s
  run voting_fed_iid_s$s algo=voting_fed partition=iid num_clients=64 seed=$s
  run voting_fed_dirichlet0.1_s$s algo=voting_fed partition=dirichlet alpha=0.1 num_clients=64 seed=$s
  run voting_centralized_s$s algo=centralized seed=$s
done
echo "E7 FINISHED"
