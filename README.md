# SS-ZSDRL

Self-supervised zero-shot disentangled representation learning for single-image dehazing (0.54 M parameters).

## Dehaze an image

    pip install -r requirements.txt
    python dehaze.py hazy.jpg clear.png

`ss_zsdrl_seed0.pt`, `seed1` and `seed2` are the three trained models of the article.

## Reproduce the study

Set `DEHAZE_ROOT` to a workspace (default `./workspace`) with this layout:

- `data/raw/`: unpacked SOTS, O-HAZE, I-HAZE, NH-HAZE and Dense-Haze; `data/GT_unique.zip`: RESIDE outdoor clear images; `data/rtts/`: RTTS photographs
- `repos/`: official repositories of the compared methods; `ck/`: their weights, LPIPS weights, AlexNet (ONNX) and NIQE parameters

Then run `prepare_data.py`, `run_all.sh` (three seeds and four ablations, about one CPU-core hour each), `evaluate.py METHOD` or `evaluate.py NAME=checkpoint`, `probe_codes.py CHECKPOINT ...`, `bench.py` and `make_statistics.py`. The paths in `prepare_data.py` and `baselines.py` follow the archives used by the authors and may need adjusting.

## Files

- `model.py`, `train.py`, `dcp.py`: network, training loop and losses, dark channel prior
- `baselines.py`, `yoly.py`: wrappers around released models; none is retrained
- `results_*.csv`: per-image scores behind the tables; `results_probes.json`, `stats.json`, `bench.json`: probes, tests and cost

Third-party code and weights are not included and keep their own licences.
