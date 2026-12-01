#!/usr/bin/env bash
set -e
for p in 0.0 0.05 0.1 0.3; do
  python hfl.py --move_prob $p --rounds 80 --devices 20 --edges 4 --alpha 0.3 --out log_p${p}.npz
done
python attack.py --logs log_p0.0.npz log_p0.05.npz log_p0.1.npz log_p0.3.npz \
                 --labels p=0.0 p=0.05 p=0.1 p=0.3 --out attack.png
