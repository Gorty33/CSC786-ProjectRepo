"""Summarize the A3-planned FRR<=1% operating rule; compare with A4's max-F1 rule."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
t = pd.read_csv(sys.argv[1]); f1 = pd.read_csv(sys.argv[2])     # FRR rule; a5_extra native/baseline (max-F1)
f1 = f1[f1.kind != "matched"]
cols = ["frr", "frr_degraded", "far", "precision", "recall", "f1", "device_recall", "dev_fa_rate", "alerts_per_dev", "ttd_median_h"]
order = ["Baseline", "LogReg", "RandomForest", "GradBoost"]; C4 = ["A->A", "A->B", "B->B", "B->A"]
pd.set_option("display.width", 250)
for name, d in [("FRR<=1% rule", t), ("max-F1 rule", f1)]:
    g = d.groupby(["condition", "model"])[cols].mean().reindex(pd.MultiIndex.from_product([C4, order])).round(3)
    print(f"\n=== {name}\n", g.to_string()); g.to_csv(f"thr_{'frr1' if 'FRR' in name else 'maxf1'}.csv")
# threshold transfer: share of seeds where test FRR stays <= 1% / 2%
tt = t.assign(ok1=t.frr <= .01, ok2=t.frr <= .02).groupby(["condition", "model"])[["frr", "ok1", "ok2", "val_frr"]].mean()
print("\n=== threshold transfer (test FRR vs 1% target)\n", tt.reindex(pd.MultiIndex.from_product([C4, order])).round(3).to_string())
tt.to_csv("thr_transfer.csv")
# learned vs baseline at the planned rule (Holm across 3 learners)
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * ps[j])); adj[j] = run
    return adj
res = []
for col in ["far", "frr", "dev_fa_rate", "device_recall", "ttd_median_h"]:
    for c in C4:
        b = t[(t.model == "Baseline") & (t.condition == c)].set_index("seed")[col]
        ds = [(t[(t.model == m) & (t.condition == c)].set_index("seed")[col] - b).dropna() for m in order[1:]]
        ps = [wilcoxon(x).pvalue if (x != 0).any() else 1.0 for x in ds]
        for m, x, p, pa in zip(order[1:], ds, ps, holm(ps)):
            res.append(dict(metric=col, cond=c, model=m, diff=x.mean(), p_holm=pa))
r = pd.DataFrame(res); r.to_csv("thr_tests.csv", index=False)
print("\n=== learned - baseline at FRR<=1% (Holm)\n", r.pivot_table(index=["metric", "model"], columns="cond", values=["diff", "p_holm"]).round(3).to_string())
