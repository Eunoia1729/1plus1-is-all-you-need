#!/bin/bash
# Extension: denser budgets inside the band with interior minima, epoch cap 6 (repetition test: no penalty up to ~6).
cd "$(dirname "$0")"
P=/home/eunoia-mac/Documents/projects/1plus1-is-all-you-need/.venv/bin/python
while pgrep -f "python sweep.py dense" > /dev/null; do sleep 30; done          # wait for the running dense sweep
for KIND in moe dense; do
  BUDGETS=3e11,7e11,1.4e12,2e12 MAX_EP=6 $P sweep.py $KIND >> sweep_${KIND}_ext.log 2>&1
done
echo EXT_DONE >> sweep_dense_ext.log
