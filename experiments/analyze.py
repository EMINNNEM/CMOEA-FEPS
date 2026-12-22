"""python analyze.py path/to/main.csv (also ablation, sensitivity, vrptw).
Requires numpy, pandas, scipy. A12 > .5 favors the reference algorithm.
Invalid metrics are excluded per indicator. Counts are reported explicitly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, adjusted[np.argsort(order)])


def analyze(path):
    study = path.stem
    data = pd.read_csv(path)
    ref = dict(vrptw="FEPSVRP_T", sensitivity="a30_b05").get(study, "CMOEA")
    if ref not in set(data.alg) and study == "ablation":
        ref = "FEPS"
    if ref not in set(data.alg) or data.duplicated(["alg", "prob", "run"]).any():
        raise ValueError("Check study filename, reference algorithm and run IDs")
    summaries, comparisons, ranks, tests, post = [], [], [], [], []
    for metric in ("IGDp", "HV"):
        lower = metric == "IGDp"
        groups = data.groupby(["prob", "alg"])[metric]
        summary = groups.agg(["size", "count", "mean", "std"])
        means = summary["mean"].unstack()
        n, k = means.shape
        if means.isna().any().any():
            print(f"{metric}: incomplete means, summary only. Check valid counts.")
            summaries.append(summary.reset_index().assign(metric=metric))
            continue
        rank = means.rank(axis=1, ascending=lower)
        summary["rank"] = rank.stack()
        summaries.append(summary.reset_index().assign(metric=metric))
        avg = rank.mean()
        for alg in means:
            ranks.append((metric, alg, avg[alg]))
        if n >= 2 and k >= 3:
            q, p = stats.friedmanchisquare(*means.to_numpy().T)
            denom = n * (k - 1) - q
            f = (n - 1) * q / denom if denom > 0 else np.inf
            tests.append((metric, n, k, q, p, f, stats.f.sf(f, k-1, (k-1)*(n-1))))
        for alg in means.columns.drop(ref):
            if n >= 2:
                diff = means[ref] - means[alg]
                if study == "ablation":
                    z = abs(avg[ref]-avg[alg]) / np.sqrt(k*(k+1)/(6*n))
                    p = 2 * stats.norm.sf(z)
                else:
                    p = stats.wilcoxon(diff).pvalue if diff.any() else 1.
                post.append((metric, ref, alg, p))
            for prob in means.index:
                x, y = (groups.get_group((prob, a)).dropna().to_numpy() for a in (ref, alg))
                if min(len(x), len(y)) < 2:
                    continue
                tied = len(np.unique(np.r_[x, y])) < len(x)+len(y)
                u, p = stats.mannwhitneyu(x, y, method="asymptotic" if tied else "exact")
                a = u / (len(x)*len(y))
                comparisons.append((metric, prob, ref, alg, len(x), len(y), 1-a if lower else a, p))

    def save(df, suffix):
        df.to_csv(path.with_name(f"{study}_{suffix}.csv"), index=False)

    save(pd.concat(summaries), "summary")
    save(pd.DataFrame(ranks, columns=["metric", "alg", "average_rank"]), "ranks")
    save(pd.DataFrame(tests, columns="metric n k chi2 p F p_F".split()), "friedman")
    for rows, cols, suffix in [
        (comparisons, "metric prob reference other n_ref n_other A12 p", "ranksum"),
        (post, "metric reference other p", "posthoc"),
    ]:
        if rows:
            df = pd.DataFrame(rows, columns=cols.split())
            if study == "ablation" and suffix == "posthoc":
                df["holm"] = holm(df.p.to_numpy())
            else:
                df["holm"] = df.groupby("metric").p.transform(lambda p: holm(p.to_numpy()))
            save(df, suffix)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
