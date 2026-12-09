"""Compromised-device counts per split per seed (Module 7 feedback). No models."""
import sys, pandas as pd
sys.path.insert(0, sys.argv[1])
from telemetry_gen import DEFAULT_CONFIG, generate
from experiments import common as C
rows = []
for seed in range(20):
    data = generate(DEFAULT_CONFIG, seed)
    for site, df in data.items():
        for part, d in C.device_split(df, seed).items():
            dev = d.groupby("device_id").is_compromised.max()
            rows.append(dict(seed=seed, site=site, split=part, devices=len(dev), comp_devices=int(dev.sum()), rows=len(d), comp_rows=int(d.is_compromised.sum())))
r = pd.DataFrame(rows); r.to_csv(sys.argv[2], index=False)
print(r.groupby(["site","split"])[["devices","comp_devices","comp_rows"]].agg(["mean","min","max"]).round(1))
