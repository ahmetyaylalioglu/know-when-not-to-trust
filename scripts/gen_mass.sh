#!/bin/bash
# Peg-mass data (docs/hypotheses_mass.md): demos 0-249 replayed at each mass level (nominal + the cycled failure
# type), plus obstructed for demos 0-59; 4 shards in parallel per level. Resumable (existing files are skipped).
PY=.venv/Scripts/python.exe
for s in "$@"; do
  d=data/mass_x$s
  for st in 0 63 126 189; do
    $PY src/sim/generate.py --out $d/main_$st --start $st --n 63 --mass-scale $s > notes/logs/mass_x${s}_$st.log 2>&1 &
  done
  $PY src/sim/obstruct.py --out $d/obstructed --start 0 --n 60 --mass-scale $s > notes/logs/mass_x${s}_obst.log 2>&1 &
  wait
  echo "level x$s done: $(cat $d/*/index.csv | grep -vc '^file') kept, $(cat $d/*/rejected.csv | grep -vc '^file') rejected"
done
