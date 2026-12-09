"""A5: the operating rule planned in Assignment 3.

A3 fixed the threshold, before any testing, as the one holding the false-reject
rate at or below 1% on validation data, and planned to measure threshold
transfer: the held-out site's error rates against that 1% target.
A4 used a max-F1 threshold instead. This script applies the planned rule to the
same frozen models (refit deterministically, same seeds/grids as A4) and reports
row- and device-level results at it, including the FRR actually reached at test.

    python -m experiments.a5_threshold --seeds 0 1 ... 19 --out results/a5_threshold
"""
from __future__ import annotations
import argparse, pathlib, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from telemetry_gen import DEFAULT_CONFIG, generate                    # noqa: E402
from experiments import common as C                                   # noqa: E402
from experiments import baseline as bl                                # noqa: E402
from experiments.a5_extra import device_metrics, check_versions       # noqa: E402

FRR_TARGET = 0.01


def frr_threshold(y, s, target=FRR_TARGET):
    """Lowest threshold whose validation FRR (non-compromised rows flagged) <= target."""
    sb = np.sort(np.asarray(s)[np.asarray(y) == 0])[::-1]         # benign scores, high to low
    k = int(np.floor(target * len(sb)))                           # benign rows allowed above threshold
    return float(np.nextafter(sb[k], np.inf))                     # strictly above the (k+1)-th score


def run(seeds, out):
    check_versions()
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    f = out / "metrics.csv"
    done = set(pd.read_csv(f).seed) if f.exists() else set()
    for seed in seeds:
        if seed in done:
            continue
        t0, rows = time.time(), []
        data = generate(DEFAULT_CONFIG, seed)
        splits = {k: C.device_split(v, seed) for k, v in data.items()}
        for src, tgt in (("A", "B"), ("B", "A")):
            tr, va = splits[src]["train"], splits[src]["val"]
            fitted = [("Baseline", bl.calibrate(tr))]
            fitted += [(n, C.tune_and_fit(n, tr, va, seed)[0]) for n in C.MODELS]
            for name, m in fitted:
                sv = C.score(name, m, va)
                thr = frr_threshold(va.is_compromised, sv)
                val_frr = float((sv[va.is_compromised.values == 0] >= thr).mean())
                for site in (src, tgt):
                    te = splits[site]["test"]
                    s = C.score(name, m, te)
                    r = C.evaluate(te.is_compromised, s, thr, te)
                    r.update(device_metrics(te, s >= thr))
                    r.update(seed=seed, source=src, test=site, model=name, rule="FRR<=1%",
                             condition=f"{src}->{site}", threshold=thr, val_frr=val_frr)
                    rows.append(r)
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--out", default="results/a5_threshold")
    a = ap.parse_args()
    run(a.seeds, a.out)
