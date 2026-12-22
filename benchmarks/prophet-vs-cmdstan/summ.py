"""Summarize bench.py's results.jsonl: speedups, predict times, gaps against the noise floor, and MCMC diagnostics."""
import json
import sys

import numpy as np

with open(sys.argv[1]) as f:
    rows = [json.loads(line) for line in f]
errors = [(r["series"], r["config"], k, v) for r in rows for k, v in r.items() if k.endswith("_error")]


def ms(s):
    return f"{1e3 * s:.1f}" if s < 1 else f"{1e3 * s:,.0f}"


print("| series | n | config | fit ms: stan / backend / augurs | fit speedup: backend / augurs | predict ms: stan / augurs | horizon gap %: noise / backend / augurs |")
print("|---|---:|---|---|---|---|---|")
for r in rows:
    g = lambda k, r=r: r.get(k, float("nan"))
    print(
        f"| {r['series']} | {r['n']:,} | {r['config']} "
        f"| {ms(g('stan_fit'))} / {ms(g('backend_fit'))} / {ms(g('augurs_fit'))} "
        f"| {g('stan_fit') / g('backend_fit'):.0f}× / {g('stan_fit') / g('augurs_fit'):.0f}× "
        f"| {ms(g('stan_predict'))} / {ms(g('augurs_predict'))} "
        f"| {100 * g('noise_horizon_gap'):.2f} / {100 * g('backend_horizon_gap'):.2f} / {100 * g('augurs_horizon_gap'):.2f} |"
    )

print()
cfgs = sorted({r["config"] for r in rows}, key=[r["config"] for r in rows].index)
print("| config | cases | fit speedup, geometric mean: backend / augurs | range | predict speedup, augurs | horizon gap above noise floor (augurs > 2 × noise + 0.5%) |")
print("|---|---:|---|---|---|---|")
for c in cfgs + ["all"]:
    rs = [r for r in rows if c in ("all", r["config"]) and "augurs_fit" in r and "stan_fit" in r]
    if not rs:
        continue
    sa = np.array([r["stan_fit"] / r["augurs_fit"] for r in rs])
    sb = np.array([r["stan_fit"] / r["backend_fit"] for r in rs if "backend_fit" in r])
    sp = np.array([r["stan_predict"] / r["augurs_predict"] for r in rs if "augurs_predict" in r])
    gm = lambda a: float(np.exp(np.log(a).mean()))
    above = [
        f"{r['series']} ({100 * r['augurs_horizon_gap']:.1f}% vs {100 * r['noise_horizon_gap']:.1f}%)"
        for r in rs
        if r.get("augurs_horizon_gap", 0) > 2 * r.get("noise_horizon_gap", 0) + 0.005
    ]
    print(f"| {c} | {len(rs)} | {gm(sb):.0f}× / {gm(sa):.0f}× | {sa.min():.0f}–{sa.max():.0f}× | {gm(sp):.0f}× | {'; '.join(above) or 'none'} |")

# MCMC diagnostics: each cell is stan / backend / augurs.
VARIANTS = ("stan", "backend", "augurs")
mcmc = [r for r in rows if "mcmc" in r["config"]]
for r in mcmc:
    for v in VARIANTS:
        if f"{v}_min_ess" in r:
            r[f"{v}_ess_per_s"] = r[f"{v}_min_ess"] / r[f"{v}_fit"]


def cells(r, key, fmt, variants=VARIANTS):
    return " / ".join(fmt(r[f"{v}_{key}"]) if f"{v}_{key}" in r else "–" for v in variants)


print()
print("| series | n | fit s | divergent draws | draws at the maximum tree depth | min ESS | min ESS/s | max R-hat | chains moved: backend / augurs |")
print("|---|---:|---|---|---|---|---|---|---|")
for r in mcmc:
    print(
        f"| {r['series']} | {r['n']:,} | {cells(r, 'fit', lambda s: f'{s:.2f}')} "
        f"| {cells(r, 'divergences', str)} | {cells(r, 'max_depth_hits', str)} "
        f"| {cells(r, 'min_ess', lambda x: f'{x:.0f}')} | {cells(r, 'ess_per_s', lambda x: f'{x:,.0f}')} "
        f"| {cells(r, 'max_rhat', lambda x: f'{x:.2f}')} | {cells(r, 'chains_moved', str, VARIANTS[1:])} |"
    )
print()
for v in VARIANTS:
    rs = [r for r in mcmc if f"{v}_min_ess" in r]
    if rs:
        depth = sum(r[f"{v}_max_depth_hits"] for r in rs) / sum(r[f"{v}_draws"] for r in rs)
        print(
            f"{v}: {len(rs)} fits, median min ESS {np.median([r[f'{v}_min_ess'] for r in rs]):.0f}, "
            f"max R-hat above 1.05 in {sum(r[f'{v}_max_rhat'] > 1.05 for r in rs)}, "
            f"{100 * depth:.0f}% of draws at the maximum tree depth, "
            f"{sum(r[f'{v}_divergences'] for r in rs)} divergent draws"
        )

print()
print("errors:", errors or "none")
