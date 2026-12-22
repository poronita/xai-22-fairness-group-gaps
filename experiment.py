"""Selection rate and error rates per group, with a proxy feature in play."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 73


def make_data(n=8000, seed=SEED):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n)
    skill = rng.normal(0, 1, n)
    postcode = group + rng.normal(0, 0.5, n)  # stands in for the group
    past = (skill - 0.8 * group + rng.normal(0, 0.7, n) > 0).astype(int)  # biased history
    return np.column_stack([skill, postcode]), past, group


def group_report(y, pred, group):
    rows = []
    for g in np.unique(group):
        m = group == g
        rows.append({"group": int(g), "selected": pred[m].mean(),
                     "true_positive_rate": pred[m & (y == 1)].mean(),
                     "false_positive_rate": pred[m & (y == 0)].mean()})
    return pd.DataFrame(rows)


def run():
    X, y, g = make_data()
    Xtr, Xte, ytr, yte, gtr, gte = train_test_split(X, y, g, random_state=SEED)
    out = []
    for name, cols in [("skill only", [0]), ("skill + postcode", [0, 1])]:
        pred = LogisticRegression().fit(Xtr[:, cols], ytr).predict(Xte[:, cols])
        out.append(group_report(yte, pred, gte).assign(model=name))
    table = pd.concat(out)[["model", "group", "selected", "true_positive_rate", "false_positive_rate"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    table.pivot(index="model", columns="group", values="selected").plot.bar(ax=ax, rot=0)
    ax.set_ylabel("share selected")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
