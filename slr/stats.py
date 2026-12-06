"""Summaries and paired comparisons of result tables."""
import numpy as np
import pandas as pd


def mean_std_table(df, rows, cols, metric, row_order=None, col_order=None):
    "'mean ± std' of `metric` with `rows` as index and `cols` as columns."
    g = df.groupby([rows, cols])[metric]
    t = (g.mean().map("{:.3f}".format) + " ± " + g.std().fillna(0).map("{:.3f}".format)).unstack(cols)
    return t.reindex(index=[r for r in (row_order or t.index) if r in t.index],
                     columns=[c for c in (col_order or t.columns) if c in t.columns])


def paired(res, a, b, ks, method="finetune", metric="acc", n_boot=5000, seed=0):
    """Source a vs source b on the same (fold, k-shot sample): mean difference in points, 95% bootstrap
    interval over the paired runs, and how often a beats b."""
    r = res[res.method == method]
    out = []
    for k in ks:
        A = r[(r.source == a) & (r.k == k)].set_index(["fold", "seed"])[metric]
        B = r[(r.source == b) & (r.k == k)].set_index(["fold", "seed"])[metric]
        d = (A - B).dropna().to_numpy() * 100
        if len(d) == 0:
            continue
        boots = np.random.default_rng(seed).choice(d, size=(n_boot, len(d))).mean(1)
        out.append({"k": k, "diff (points)": d.mean(), "CI low": np.percentile(boots, 2.5),
                    "CI high": np.percentile(boots, 97.5), "A wins": f"{(d > 0).sum()}/{len(d)}"})
    return pd.DataFrame(out).set_index("k").round(1) if out else pd.DataFrame()
