"""Run: python analysis-final.py path/to/urbandata.csv [results.json].

Changes from analysis-audited.py:
- material_flexibility values above Tukey's far-out fence (Q3 + 3 x IQR of the fitting
  rows) are treated as missing and median-imputed, like the other gaps;
- 12 configurations (4 per model family) instead of 9;
- season breakdowns of failure rate (development rows) and recall (test rows).
"""
import sys
import json
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
raw_flexibility = df.material_flexibility.copy()
season_lengths = df.inspection_season.str.len().value_counts().to_dict()
df["inspection_season"] = df.inspection_season.replace({"sumer": "summer"})
df["inspection_window"] = df.inspection_window.replace({"morni7ng": "morning"})
categories = {"inspection_season": ["winter", "spring", "summer", "autumn"],
              "inspection_window": ["morning", "afternoon", "night"]}
numeric = df.columns.drop(["failure", "inspector_id", *categories]).tolist()
for field, allowed in categories.items():
    if not df[field].isin(allowed).all():
        raise ValueError(f"Unexpected value in {field}")
assert df.failure.isin([0, 1]).all()
y = df.failure.to_numpy()
rng = np.random.default_rng(42)
parts = [[], [], []]
for label in [0, 1]:
    indices = rng.permutation(np.flatnonzero(y == label))
    count = len(indices)
    for part, group in zip(parts, np.split(indices, [round(.6*count), round(.8*count)])):
        part.extend(group)
train, val, test = map(np.array, parts)
assert len(np.unique(np.concatenate(parts))) == len(df) == sum(map(len, parts))


def fence(fit):
    q1, q3 = df.material_flexibility.iloc[fit].quantile([.25, .75])
    return q3 + 3*(q3 - q1)


def cleaned(fit):
    data = df[numeric].copy()
    data.loc[data.material_flexibility > fence(fit), "material_flexibility"] = np.nan
    return data


def prepare(fit):
    data = cleaned(fit)
    num = data.fillna(data.iloc[fit].median()).to_numpy()
    num = (num - num[fit].mean(axis=0)) / num[fit].std(axis=0)
    return np.column_stack([num] + [(df[key] == value).to_numpy()
                           for key, levels in categories.items() for value in levels])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -45, 45)))


def logistic(x, target, penalty):
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(design.shape[1])
    ridge = np.diag([0] + [penalty] * x.shape[1])
    for _ in range(60):
        p = sigmoid(design @ beta)
        h = design.T @ ((p * (1-p))[:, None] * design) + ridge
        step = np.linalg.solve(h, design.T @ (p-target) + ridge @ beta)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return lambda xx: sigmoid(beta[0] + xx @ beta[1:])


def tree(x, target, setting):
    depth, leaf = setting

    def grow(rows, remaining):
        t = target[rows]
        n = len(t)
        best = t.sum()**2 / n
        split = None
        if remaining and n >= 2*leaf and 0 < t.sum() < n:
            for j in range(x.shape[1]):
                order = rows[np.argsort(x[rows, j])]
                v = x[order, j]
                k = np.arange(leaf, n-leaf+1)
                k = k[v[k-1] < v[k]] if len(k) else k
                if not len(k):
                    continue
                s = np.cumsum(target[order])[k-1]
                gains = s**2/k + (t.sum()-s)**2/(n-k)
                index = np.argmax(gains)
                if gains[index] > best + 1e-12:
                    best = gains[index]
                    cut = k[index]
                    split = j, (v[cut-1]+v[cut])/2, order[:cut], order[cut:]
        if split is None:
            return float(t.mean())
        j, mid, left, right = split
        return j, mid, grow(left, remaining-1), grow(right, remaining-1)
    root = grow(np.arange(len(x)), depth)

    def score(row):
        node = root
        while isinstance(node, tuple):
            j, mid, left, right = node
            node = left if row[j] <= mid else right
        return node

    def predict_rows(xx):
        return np.array([score(row) for row in xx])
    predict_rows.root = root
    return predict_rows


def neural(x, target, setting):
    width, rate = setting
    gen = np.random.default_rng(42)
    w = gen.normal(0, 1/np.sqrt(x.shape[1]), (x.shape[1], width))
    b = np.zeros(width)
    v = gen.normal(0, 1/np.sqrt(width), width)
    intercept = 0.
    for _ in range(1200):
        hidden = np.tanh(x @ w + b)
        delta = (sigmoid(hidden @ v + intercept) - target) / len(x)
        back = delta[:, None] * v * (1-hidden**2)
        w -= rate * (x.T @ back + .001*w)
        b -= rate * back.sum(axis=0)
        v -= rate * (hidden.T @ delta + .001*v)
        intercept -= rate * delta.sum()
    return lambda xx: sigmoid(np.tanh(xx @ w + b) @ v + intercept)


def metrics(target, scores):
    prediction = (scores >= .5).astype(int)
    tn, fp, fn, tp = np.bincount(2*target + prediction, minlength=4)
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                f1=float(2*tp/max(1, 2*tp+fp+fn)), precision=float(tp/max(1, tp+fp)),
                recall=float(tp/(tp+fn)), accuracy=float((tn+tp)/len(target)))


grid = [
    ("Logistic regression", logistic, [(.01, "L2 penalty 0.01"), (.1, "L2 penalty 0.1"),
                                       (1, "L2 penalty 1"), (10, "L2 penalty 10")]),
    ("Decision tree", tree, [((2, 5), "Depth 2, leaf ≥5"), ((4, 5), "Depth 4, leaf ≥5"),
                             ((8, 5), "Depth 8, leaf ≥5"), ((4, 10), "Depth 4, leaf ≥10")]),
    ("Neural network", neural, [((4, .08), "4 units, rate 0.08"), ((8, .08), "8 units, rate 0.08"),
                                ((16, .08), "16 units, rate 0.08"), ((16, .02), "16 units, rate 0.02")]),
]
x = prepare(train)
runs = []
for family, model, settings in grid:
    for setting, caption in settings:
        result = metrics(y[val], model(x[train], y[train], setting)(x[val]))
        runs.append(dict(family=family, setting=caption, **result))
        print(family, caption, {k: round(v, 3) for k, v in result.items()})
winner = max(range(len(runs)), key=lambda i: runs[i]["f1"])
family, model, settings = next(g for g in grid if g[0] == runs[winner]["family"])
setting = next(s for s, c in settings if c == runs[winner]["setting"])
development = np.r_[train, val]
x = prepare(development)
predict = model(x[development], y[development], setting)
test_scores = predict(x[test])
final = metrics(y[test], test_scores)
print("Splits (total, failures):", [(len(s), int(y[s].sum())) for s in parts])
print("Winner:", runs[winner]["family"], runs[winner]["setting"], final)

n = final["tp"] + final["fn"]
z = 1.95996398454
r = final["recall"]
denominator = 1 + z*z/n
center = (r + z*z/(2*n))/denominator
margin = z*np.sqrt(r*(1-r)/n + z*z/(4*n*n))/denominator

root = None
if family == "Decision tree" and isinstance(predict.root, tuple):
    j, mid = predict.root[:2]
    names = numeric + [f"{k}={v}" for k, levels in categories.items() for v in levels]
    cut = mid
    if j < len(numeric):
        column = cleaned(development)[numeric[j]].iloc[development]
        column = column.fillna(column.median())
        cut = mid * column.std(ddof=0) + column.mean()
    left = x[development, j] <= mid
    test_left = x[test, j] <= mid
    missed = (y[test] == 1) & (test_scores < .5)
    root = dict(feature=names[j], cut=float(cut),
                dev_left=[int(y[development][left].sum()), int(left.sum())],
                dev_right=[int(y[development][~left].sum()), int((~left).sum())],
                test_left=[int(((y[test] == 1) & test_left).sum()), int((missed & test_left).sum())],
                test_right=[int(((y[test] == 1) & ~test_left).sum()), int((missed & ~test_left).sum())])
    print("Root split:", root)

debris = df.surface_debris.iloc[development]
debris_groups = []
for low, high, label in zip([-np.inf, 8.5, 9.0, 9.5, 10.0], [8.5, 9.0, 9.5, 10.0, np.inf],
                            ["≤8.50", "(8.50, 9.00]", "(9.00, 9.50]", "(9.50, 10.00]", ">10.00"]):
    group = ((debris > low) & (debris <= high)).to_numpy()
    debris_groups.append(dict(label=label, count=int(group.sum()), failures=int(y[development][group].sum())))

seasons = []
for name in ["summer", "autumn", "spring", "winter"]:
    dev_rows = (df.inspection_season.iloc[development] == name).to_numpy()
    test_rows = (df.inspection_season.iloc[test] == name).to_numpy()
    failed = test_rows & (y[test] == 1)
    seasons.append(dict(season=name, dev_blocks=int(dev_rows.sum()), dev_failures=int(y[development][dev_rows].sum()),
                        test_failures=int(failed.sum()), test_missed=int((failed & (test_scores < .5)).sum()),
                        test_false_alarms=int((test_rows & (y[test] == 0) & (test_scores >= .5)).sum())))
print("Seasons:", seasons)

outliers = int((raw_flexibility > fence(train)).sum())
results = dict(
    season_lengths=season_lengths, runs=runs, winner=winner, final=final,
    recall_interval=[float(center-margin), float(center+margin)],
    majority_accuracy=float(max(y[test].mean(), 1-y[test].mean())),
    fence_train=float(fence(train)), fence_development=float(fence(development)),
    flexibility_outliers=outliers, missing_cells=int(df[numeric].isna().sum().sum()),
    flexibility_raw=[float(v) for v in raw_flexibility.dropna()],
    flexibility_clean=[float(v) for v in cleaned(train).material_flexibility.dropna()],
    flexibility_max_clean=float(cleaned(train).material_flexibility.max()),
    root=root, debris_groups=debris_groups, seasons=seasons)
print("Fence (train / development):", results["fence_train"], results["fence_development"], "outliers", outliers)
print("Wilson 95% recall interval:", results["recall_interval"])
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False)
