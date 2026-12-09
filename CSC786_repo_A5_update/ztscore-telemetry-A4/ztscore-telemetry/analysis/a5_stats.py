"""A5 supplementary statistics from the stored A4 20-seed results (no retraining).
1) Holm-adjusted Wilcoxon p-values for H1 (in-dist PR-AUC) and H2 (transfer gap)
2) FAR at the A3-planned 1% FRR value, read off the stored test-set FAR/FRR curves
"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = sys.argv[1]
m = pd.read_csv(f"{R}/results/main20/metrics.csv")
g = pd.read_csv(f"{R}/results/paper20/gaps_pr_auc.csv")
L = ["LogReg", "RandomForest", "GradBoost"]

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * ps[j])); adj[j] = run
    return adj

out = []
for cond in ["A->A", "B->B"]:
    base = m[(m.model == "Baseline") & (m.condition == cond)].set_index("seed").pr_auc
    ps, ds, wins = [], [], []
    for mod in L:
        x = m[(m.model == mod) & (m.condition == cond)].set_index("seed").pr_auc
        d = (x - base).loc[base.index]; ps.append(wilcoxon(d).pvalue); ds.append(d.mean()); wins.append(int((d > 0).sum()))
    for mod, d, p, pa, w in zip(L, ds, ps, holm(ps), wins):
        out.append(dict(test="H1 in-dist PR-AUC", cond=cond, model=mod, diff=d, wins=w, p=p, p_holm=pa))
for src in ["A", "B"]:
    b = g[(g.model == "Baseline") & (g.source == src)].set_index("seed").transfer_gap
    ps, ds, rows = [], [], []
    for mod in L:
        x = g[(g.model == mod) & (g.source == src)].set_index("seed").transfer_gap
        d = (x - b).loc[b.index]; ps.append(wilcoxon(d).pvalue); ds.append(d.mean())
    for mod, d, p, pa in zip(L, ds, ps, holm(ps)):
        out.append(dict(test="H2 transfer gap - baseline", cond=f"source {src}", model=mod, diff=d, wins=np.nan, p=p, p_holm=pa))
st = pd.DataFrame(out); st.to_csv("holm.csv", index=False); print(st.round(4).to_string())

grid = np.linspace(0, 1, 101)
cur = pd.DataFrame(json.load(open(f"{R}/results/main20/far_frr_curves.json")))
def far_at(frr, budget=0.01):
    frr = np.asarray(frr)            # FRR at each FAR grid point; non-increasing in FAR
    ok = np.where(frr <= budget)[0]
    return grid[ok[0]] if len(ok) else 1.0
cur["far_at_1pct"] = cur.frr.apply(far_at)
cur["cond"] = cur.source + "->" + cur.test
t = cur.groupby(["model", "cond"]).far_at_1pct.agg(["mean", "std"]).round(3)
t.to_csv("far_at_frr1.csv"); print(t)
