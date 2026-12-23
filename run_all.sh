cd "$(dirname "$0")"; mkdir -p runs results
( for s in 0 1 2; do python3 train.py full --seed $s > runs/full_s$s.txt 2>&1; done ) &
( python3 train.py nocfd --no cfd > runs/nocfd.txt 2>&1; python3 train.py nocon --no con > runs/nocon.txt 2>&1; python3 train.py notransfer --no transfer > runs/notransfer.txt 2>&1; python3 train.py nodcp --no dcp > runs/nodcp.txt 2>&1 ) &
wait
