"""Aggregate the A5 supplementary run (matched representation + device-level metrics).
Paired two-sided Wilcoxon over 20 seeds, Holm-adjusted across the three learners per family."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "."
L = ["LogReg", "RandomForest", "GradBoost"]
C4 = ["A->A", "A->B", "B->B", "B->A"]

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * ps[j])); adj[j] = run
    return adj

def get(kind, model, cond, col):
    x = d[(d.kind == kind) & (d.model == model) & (d.condition == cond)]
    return x.set_index("seed")[col].sort_index()

def wtest(x, y):
    dd = (x - y).dropna()
    return (np.nan if (dd == 0).all() else wilcoxon(dd).pvalue), dd.mean(), int((dd > 0).sum()), len(dd)

lab = lambda k, m: "Baseline" if k == "baseline" else f"{m} ({k})"
rows = [("baseline", "Baseline")] + [(k, m) for k in ("native", "matched") for m in L]

# 1) PR-AUC table, matched vs native vs baseline
t = pd.DataFrame({c: {lab(k, m): f"{get(k,m,c,'pr_auc').mean():.3f}±{get(k,m,c,'pr_auc').std():.3f}" for k, m in rows} for c in C4})
print("PR-AUC\n", t.to_string()); t.to_csv(f"{out}/extra_prauc.csv")

res = []
# H1 with matched inputs: matched learner vs baseline, in-distribution
for c in ["A->A", "B->B"]:
    ps = [wtest(get("matched", m, c, "pr_auc"), get("baseline", "Baseline", c, "pr_auc")) for m in L]
    for m, (p, diff, w, n), pa in zip(L, ps, holm([p[0] for p in ps])):
        res.append(dict(family="H1 matched vs baseline", cond=c, model=m, diff=diff, wins=f"{w}/{n}", p=p, p_holm=pa))
# matched vs native (all conditions)
for c in C4:
    ps = [wtest(get("matched", m, c, "pr_auc"), get("native", m, c, "pr_auc")) for m in L]
    for m, (p, diff, w, n), pa in zip(L, ps, holm([p[0] for p in ps])):
        res.append(dict(family="matched minus native", cond=c, model=m, diff=diff, wins=f"{w}/{n}", p=p, p_holm=pa))
# transfer gap with matched inputs
def tgap(kind, model, src):
    tgt = "B" if src == "A" else "A"
    return get(kind, model, f"{tgt}->{tgt}", "pr_auc") - get(kind, model, f"{src}->{tgt}", "pr_auc")
def sgap(kind, model, src):
    tgt = "B" if src == "A" else "A"
    return get(kind, model, f"{src}->{src}", "pr_auc") - get(kind, model, f"{src}->{tgt}", "pr_auc")
gaps = []
for src in "AB":
    for k, m in rows:
        gaps.append(dict(source=src, method=lab(k, m), d_src=sgap(k, m, src).mean(), d_tr=tgap(k, m, src).mean()))
    ps = [wtest(tgap("matched", m, src), tgap("baseline", "Baseline", src)) for m in L]
    for m, (p, diff, w, n), pa in zip(L, ps, holm([p[0] for p in ps])):
        res.append(dict(family="transfer gap matched - baseline", cond=f"source {src}", model=m, diff=diff, wins=f"{w}/{n}", p=p, p_holm=pa))
    ps = [wtest(get("matched", m, f"{src}->{'B' if src=='A' else 'A'}", "pr_auc"),
                get("baseline", "Baseline", f"{src}->{'B' if src=='A' else 'A'}", "pr_auc")) for m in L]
    for m, (p, diff, w, n), pa in zip(L, ps, holm([p[0] for p in ps])):
        res.append(dict(family="cross-site PR-AUC matched - baseline", cond=f"source {src}", model=m, diff=diff, wins=f"{w}/{n}", p=p, p_holm=pa))
g = pd.DataFrame(gaps); print("\nGAPS\n", g.round(3).to_string()); g.to_csv(f"{out}/extra_gaps.csv", index=False)

# 2) device-level table (native + baseline primary; matched shown too)
dev_cols = ["device_recall", "dev_fa_rate", "alerts_per_dev", "flagged_h_per_dev", "ttd_median_h", "ttd_24h", "pre_onset_alerts"]
dv = d.groupby(["kind", "model", "condition"])[dev_cols].mean()
print("\nDEVICE (mean over seeds)\n", dv.round(3).to_string()); dv.round(4).to_csv(f"{out}/extra_device.csv")
for col in ["dev_fa_rate", "alerts_per_dev", "device_recall", "ttd_median_h", "ttd_24h"]:
    for c in C4:
        ps = [wtest(get("native", m, c, col), get("baseline", "Baseline", c, col)) for m in L]
        for m, (p, diff, w, n), pa in zip(L, ps, holm([p[0] for p in ps])):
            res.append(dict(family=f"device {col} native - baseline", cond=c, model=m, diff=diff, wins=f"{w}/{n}", p=p, p_holm=pa))
r = pd.DataFrame(res); r.to_csv(f"{out}/extra_tests.csv", index=False)
pd.set_option("display.width", 200)
print("\nTESTS\n", r.round(4).to_string())
