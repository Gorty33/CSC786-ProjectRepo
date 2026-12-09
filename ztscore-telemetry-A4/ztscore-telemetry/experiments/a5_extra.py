"""A5 supplementary analyses requested in the Module 7 progress review.

  1) Matched representation: learned models trained on the baseline's own
     normalized trust attributes (source-calibrated, Eq. 5), so baseline and
     learners see identical inputs and identical site information.
  2) Device-level operation: per-device false alarms over the 7-day window and
     time to detection, next to device recall.

Same generator, seeds, device splits, grids, source-only tuning and max-F1
source-validation thresholds as the A4 main matrix (experiments/run_experiments.py).
Native learned models are refit with the same seeds, so their PR-AUC must
reproduce results/main20/metrics.csv exactly (checked in check_native()).

Usage (from the ztscore-telemetry root):
    python -m experiments.a5_extra --seeds 0 1 ... 19 --out results/a5_extra
Resumable: seeds already present in the output folder are skipped.
"""
from __future__ import annotations

import argparse, json, pathlib, platform, sys, time, warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from telemetry_gen import DEFAULT_CONFIG, generate                    # noqa: E402
from experiments import common as C                                   # noqa: E402
from experiments import baseline as bl                                # noqa: E402

warnings.filterwarnings("ignore")
HOURS = 168                                    # observation window per device


# ---- matched representation -------------------------------------------------
def matched_matrix(df: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    """The baseline's normalized attributes a_i in [0,1] after source calibration.
    Identical inputs and identical site information to the hand-weighted score."""
    return bl.normalize(bl.apply_calibration(df, calibration)).astype(float)


def tune_and_fit_matched(name, tr, va, calibration, seed):
    """Same grid search as C.tune_and_fit, on the matched representation."""
    Xtr, Xva = matched_matrix(tr, calibration), matched_matrix(va, calibration)
    best = (-1, None, None)
    for p in C.GRIDS[name]:
        m = C.make_model(name, p, seed).fit(Xtr, tr.is_compromised)
        s = average_precision_score(va.is_compromised, m.predict_proba(Xva)[:, 1])
        if s > best[0]:
            best = (s, p, m)
    return best[2], best[1], best[0]


def score_any(kind, name, model, df, calibration):
    if kind == "matched":
        return model.predict_proba(matched_matrix(df, calibration))[:, 1]
    return C.score(name, model, df)            # native learned models and the baseline


# ---- device-level metrics ---------------------------------------------------
def device_metrics(df: pd.DataFrame, flag: np.ndarray) -> dict:
    """Device-level view of one operating point.

    alert episode     = a run of consecutive flagged hours on one device
    benign devices    = test devices never compromised during the window
    dev_fa_rate       = share of benign devices with >= 1 alert in the 7 days
    alerts_per_dev    = alert episodes per benign device per week
    flagged_h_per_dev = flagged hours per benign device per week
    device_recall     = share of compromised devices flagged on >= 1 compromised row (A4 definition)
    ttd_*             = hours from compromise onset to first flagged compromised row,
                        over detected devices; ttd_24h = share of ALL compromised
                        devices detected within 24 h (undetected count as misses)
    pre_onset_alerts  = alert episodes on compromised devices before onset
    """
    d = df[["device_id", "t", "is_compromised"]].copy()
    d["flag"] = flag
    d = d.sort_values(["device_id", "t"])
    # an episode starts at a flagged hour whose previous hour (same device) was not flagged
    prev = d.groupby("device_id").flag.shift(1, fill_value=False)
    d["start"] = d.flag & ~prev
    per = d.groupby("device_id").agg(comp=("is_compromised", "max"), episodes=("start", "sum"), flagged_h=("flag", "sum"))
    benign = per[per.comp == 0]
    out = dict(n_benign_dev=len(benign), dev_fa_rate=float((benign.episodes > 0).mean()), alerts_per_dev=float(benign.episodes.mean() * HOURS / d.t.nunique()), flagged_h_per_dev=float(benign.flagged_h.mean() * HOURS / d.t.nunique()))
    comp_ids = per.index[per.comp == 1]
    ttd, pre = [], []
    for dev in comp_ids:
        g = d[d.device_id == dev]
        onset = g.loc[g.is_compromised == 1, "t"].min()
        hit = g.loc[(g.is_compromised == 1) & g.flag, "t"]
        ttd.append(float(hit.min() - onset) if len(hit) else np.nan)
        pre.append(int(g.loc[g.t < onset, "start"].sum()))
    ttd = np.array(ttd, dtype=float)
    det = ~np.isnan(ttd)
    out.update(n_comp_dev=len(comp_ids),
               device_recall=float(det.mean()) if len(ttd) else np.nan,
               ttd_median_h=float(np.median(ttd[det])) if det.any() else np.nan,
               ttd_mean_h=float(ttd[det].mean()) if det.any() else np.nan,
               ttd_24h=float((ttd[det] <= 24).sum() / len(ttd)) if len(ttd) else np.nan,
               pre_onset_alerts=float(np.mean(pre)) if pre else np.nan)
    return out


# ---- main loop ----------------------------------------------------------------
PINNED = {"numpy": "2.5.3", "pandas": "3.0.5", "scikit-learn": "1.9.1", "scipy": "1.18.1"}


def check_versions():
    """Tree models are not reproducible across library versions, so refuse to run
    unless the environment matches the versions A4 was produced with."""
    import sklearn, scipy
    have = {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}
    bad = {k: (have[k], v) for k, v in PINNED.items() if have[k] != v}
    if bad:
        raise RuntimeError("Library versions differ from A4 (have, need): " f"{bad}. Run the setup cell to install the pinned versions.")


def run(seeds, out):
    check_versions()
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    f_rows, f_chosen = out / "metrics.csv", out / "chosen_hyperparams.csv"
    done = set(pd.read_csv(f_rows).seed) if f_rows.exists() else set()
    for seed in seeds:
        if seed in done:
            print(f"seed {seed} already done, skipping", flush=True); continue
        t0 = time.time(); rows, chosen = [], []
        data = generate(DEFAULT_CONFIG, seed)
        splits = {k: C.device_split(v, seed) for k, v in data.items()}
        for src, tgt in (("A", "B"), ("B", "A")):
            tr, va = splits[src]["train"], splits[src]["val"]
            cal = bl.calibrate(tr)                             # label-free source medians
            fitted = [("baseline", "Baseline", cal)]
            for name in C.MODELS:
                m, p, vs = C.tune_and_fit(name, tr, va, seed)              # native (A4)
                fitted.append(("native", name, m))
                chosen.append(dict(seed=seed, source=src, kind="native", model=name, params=json.dumps(p), val_pr_auc=vs))
                m, p, vs = tune_and_fit_matched(name, tr, va, cal, seed)   # matched
                fitted.append(("matched", name, m))
                chosen.append(dict(seed=seed, source=src, kind="matched", model=name, params=json.dumps(p), val_pr_auc=vs))
            for kind, name, m in fitted:
                thr = C.f1_threshold(va.is_compromised, score_any(kind, name, m, va, cal))
                for test_site in (src, tgt):
                    te = splits[test_site]["test"]
                    s = score_any(kind, name, m, te, cal)
                    r = C.evaluate(te.is_compromised, s, thr, te)
                    r.update(device_metrics(te, s >= thr))
                    r.update(seed=seed, source=src, test=test_site, kind=kind, model=name, condition=f"{src}->{test_site}", shift="in" if test_site == src else "cross", threshold=thr)
                    rows.append(r)
        # append per seed, so a Colab disconnect loses at most one seed
        pd.DataFrame(rows).to_csv(f_rows, mode="a", header=not f_rows.exists(), index=False)
        pd.DataFrame(chosen).to_csv(f_chosen, mode="a", header=not f_chosen.exists(), index=False)
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    import sklearn, scipy
    (out / "run_info.json").write_text(json.dumps(dict(
        seeds=sorted(set(pd.read_csv(f_rows).seed)), split=C.SPLIT, grids=C.GRIDS,
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        sklearn=sklearn.__version__, scipy=scipy.__version__,
        cpu=platform.processor() or platform.machine()), indent=2, default=str))


def check_native(out, main="results/main20/metrics.csv"):
    """Native learned and baseline PR-AUC must match the stored A4 run."""
    a = pd.read_csv(pathlib.Path(out) / "metrics.csv")
    a = a[a.kind != "matched"]
    b = pd.read_csv(main)
    b = b[b.model.isin(["Baseline"] + C.MODELS)]
    k = ["seed", "model", "condition"]
    j = a.merge(b[k + ["pr_auc"]], on=k, suffixes=("", "_a4"))
    diff = (j.pr_auc - j.pr_auc_a4).abs().max()
    print(f"compared {len(j)} rows with A4; max |PR-AUC difference| = {diff:.2e}", "-> OK, reproduces A4" if diff < 1e-9 else "-> MISMATCH")
    return diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--out", default="results/a5_extra")
    a = ap.parse_args()
    run(a.seeds, a.out)
    check_native(a.out)
