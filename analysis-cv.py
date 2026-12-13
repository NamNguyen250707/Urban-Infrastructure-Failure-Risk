"""Run: python analysis-cv.py path/to/urbandata.csv [results.json].

Replaces analysis-final.py (removed; see commit 81ab486). Cleaning, features, the 12 configurations and the
92-row test set are identical; only model selection changes:
- the old 274-row training set and 90-row validation set are merged into one 364-row
  development set (an 80/20 split with the same test rows as analysis-final.py);
- each configuration is scored by stratified 5-fold cross-validation on those 364 rows,
  with cleaning (fence, medians, z-scores) refit inside every fold;
- the winner is the simplest configuration whose mean CV F1 is within one standard error
  of the best (one-standard-error rule), because the top scores differ by less than the
  fold-to-fold spread. The simplicity order used here is: logistic regression < decision tree
  < neural network, and inside a family a stronger L2 penalty, a shallower tree or larger
  leaf, and a narrower network count as simpler (the order of `grid` below);
- the choice uses one fold assignment (seed 0); the whole CV and one-SE choice is then
  repeated with 20 fold seeds as a stability check;
- two descriptive checks keep logistic L2 = 10 fixed across these same folds:
  season ablation and out-of-fold recall by season. Neither changes model selection;
- the test rows are scored once, for the chosen configuration only. Test scores of the
  earlier tree (analysis-final.py) had already been seen, so this is a comparison rather
  than a fully independent estimate.
"""
import sys
import json
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
raw_flexibility = df.material_flexibility.copy()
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

# Same permutation as analysis-final.py, so the 92 test rows are the same rows.
rng = np.random.default_rng(42)
development, test = [], []
for label in [0, 1]:
    indices = rng.permutation(np.flatnonzero(y == label))
    cut = round(.8*len(indices))
    development.extend(indices[:cut])
    test.extend(indices[cut:])
development, test = np.array(development), np.array(test)
assert len(np.unique(np.r_[development, test])) == len(df)



def make_folds(seed):
    folds = [[] for _ in range(5)]
    fold_rng = np.random.default_rng(seed)
    for label in [0, 1]:
        for i, row in enumerate(fold_rng.permutation(development[y[development] == label])):
            folds[i % 5].append(row)
    return [np.array(f) for f in folds]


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
    predict = lambda xx: sigmoid(beta[0] + xx @ beta[1:])
    predict.beta = beta
    return predict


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

    return lambda xx: np.array([score(row) for row in xx])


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


# Listed from simplest to most complex inside each family; families in the same order.
grid = [
    ("Logistic regression", logistic, [(10, "L2 penalty 10"), (1, "L2 penalty 1"),
                                       (.1, "L2 penalty 0.1"), (.01, "L2 penalty 0.01")]),
    ("Decision tree", tree, [((2, 5), "Depth 2, leaf ≥5"), ((4, 10), "Depth 4, leaf ≥10"),
                             ((4, 5), "Depth 4, leaf ≥5"), ((8, 5), "Depth 8, leaf ≥5")]),
    ("Neural network", neural, [((4, .08), "4 units, rate 0.08"), ((8, .08), "8 units, rate 0.08"),
                                ((16, .02), "16 units, rate 0.02"), ((16, .08), "16 units, rate 0.08")]),
]


def season_check(fold_data):
    """Compare paired folds at fixed L2 = 10, using only development predictions."""
    keep = [i for i, name in enumerate(names) if not name.startswith("inspection_season=")]
    oof = np.full(len(y), np.nan)
    without_f1 = []
    for fit, held, x in fold_data:
        full = logistic(x[fit], y[fit], 10)
        oof[held] = full(x[held])
        reduced = x[:, keep]
        no_season = logistic(reduced[fit], y[fit], 10)
        without_f1.append(metrics(y[held], no_season(reduced[held]))["f1"])

    assert np.array_equal(np.flatnonzero(np.isfinite(oof)), np.sort(development))
    # Pool the five validation folds before calculating recall for each season.
    hits = {name: int((oof[rows] >= .5).sum()) for name, rows in seasonal_failures.items()}
    return float(np.mean(without_f1)), hits


def cross_validate(folds):
    fold_data = []
    for k in range(5):
        fit = np.concatenate([folds[j] for j in range(5) if j != k])
        fold_data.append((fit, folds[k], prepare(fit)))
    runs = []
    for family, model, settings in grid:
        for setting, caption in settings:
            scores = [metrics(y[held], model(x[fit], y[fit], setting)(x[held])) for fit, held, x in fold_data]
            f1 = np.array([s["f1"] for s in scores])
            caught = sum(s["tp"] for s in scores)
            alarms = sum(s["fp"] for s in scores)
            runs.append(dict(family=family, setting=caption, cv_f1=float(f1.mean()),
                             cv_sd=float(f1.std(ddof=1)), cv_se=float(f1.std(ddof=1)/np.sqrt(5)),
                             cv_caught=int(caught), cv_false_alarms=int(alarms),
                             cv_failures=int(y[development].sum()),
                             cv_precision=float(caught/max(1, caught+alarms)),
                             cv_recall=float(caught/y[development].sum())))
    return runs, season_check(fold_data)


def one_se(runs):
    best = max(range(len(runs)), key=lambda i: runs[i]["cv_f1"])
    threshold = runs[best]["cv_f1"] - runs[best]["cv_se"]
    return best, threshold, next(i for i, r in enumerate(runs) if r["cv_f1"] >= threshold)


names = numeric + [f"{k}={v}" for k, levels in categories.items() for v in levels]
dev_failures = development[y[development] == 1]
seasonal_failures = {
    name: dev_failures[df.inspection_season.iloc[dev_failures].to_numpy() == name]
    for name in categories["inspection_season"]
}
folds = make_folds(0)
runs, initial_check = cross_validate(folds)
for r in runs:
    print(f"{r['family']:20s} {r['setting']:20s} CV F1 {r['cv_f1']:.3f} ± {r['cv_sd']:.3f}"
          f"  caught {r['cv_caught']}/{r['cv_failures']}")

repeat_f1, repeat_pick = [], []
season_checks = []
l2_index = next(i for i, r in enumerate(runs) if r["setting"] == "L2 penalty 10")
for seed in range(20):
    repeat_runs, check = (runs, initial_check) if seed == 0 else cross_validate(make_folds(seed))
    without_f1, hits = check
    season_checks.append(dict(seed=seed, with_season=repeat_runs[l2_index]["cv_f1"],
                              without_season=without_f1, detected=hits))
    repeat_f1.append([r["cv_f1"] for r in repeat_runs])
    repeat_pick.append(one_se(repeat_runs)[2])
repeat_f1 = np.array(repeat_f1)
repeats = [dict(family=r["family"], setting=r["setting"], mean_f1=float(repeat_f1[:, i].mean()),
                sd_f1=float(repeat_f1[:, i].std(ddof=1)), times_best=int((repeat_f1.argmax(1) == i).sum()),
                times_chosen=int(repeat_pick.count(i))) for i, r in enumerate(runs)]
print("20 repeats (mean F1, SD across repeats, times best, times chosen by one-SE):")
for r in sorted(repeats, key=lambda r: -r["mean_f1"]):
    print(f"  {r['family']:20s} {r['setting']:20s} {r['mean_f1']:.4f} {r['sd_f1']:.4f}"
          f" {r['times_best']:2d}/20 {r['times_chosen']:2d}/20")

# Each repeat uses the same 364 blocks. The 20 repeats are not independent samples.
with_season = repeat_f1[:, l2_index]
without_season = np.array([c["without_season"] for c in season_checks])
ablation = dict(mean_f1_with=float(with_season.mean()), mean_f1_without=float(without_season.mean()),
                mean_difference=float((with_season - without_season).mean()),
                better_with=int((with_season > without_season).sum()))
print("Season ablation (logistic L2 = 10):", ablation)
recall_by_season = {}
season_summary = {}
for name, rows in seasonal_failures.items():
    if not len(rows):
        raise ValueError(f"No development failures in {name} to estimate recall")
    recall = np.array([c["detected"][name] for c in season_checks]) / len(rows)
    recall_by_season[name] = recall
    season_summary[name] = dict(failures=len(rows), mean_recall=float(recall.mean()))
    print(f"{name}: mean out-of-fold recall {recall.mean():.1%} ({len(rows)} failures)")
higher = int((recall_by_season["summer"] > recall_by_season["autumn"]).sum())
print(f"Summer recall exceeded autumn recall in {higher}/{len(season_checks)} repeats")
season_analysis = dict(logistic_l2=10, ablation=ablation, out_of_fold=season_summary,
                       summer_above_autumn=higher, repeats=season_checks)

x_dev = prepare(development)
best, threshold, winner = one_se(runs)
print("Best CV:", runs[best]["family"], runs[best]["setting"], "threshold", round(threshold, 3))
print("Winner (one-SE rule):", runs[winner]["family"], runs[winner]["setting"])

family, model, settings = next(g for g in grid if g[0] == runs[winner]["family"])
setting = next(s for s, c in settings if c == runs[winner]["setting"])
predict = model(x_dev[development], y[development], setting)
test_scores = predict(x_dev[test])
final = metrics(y[test], test_scores)
print("Final test:", final)

n = final["tp"] + final["fn"]
z = 1.95996398454
r = final["recall"]
denominator = 1 + z*z/n
center = (r + z*z/(2*n))/denominator
margin = z*np.sqrt(r*(1-r)/n + z*z/(4*n*n))/denominator

coefficients = None
if family == "Logistic regression":
    coefficients = sorted([dict(feature=name, coefficient=float(b), odds_ratio=float(np.exp(b)))
                           for name, b in zip(names, predict.beta[1:])],
                          key=lambda c: -abs(c["coefficient"]))
    for c in coefficients[:6]:
        print(f"  {c['feature']:32s} {c['coefficient']:+.2f}")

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

results = dict(
    runs=runs, repeats=repeats, best=best, winner=winner, one_se_threshold=float(threshold), final=final,
    recall_interval=[float(center-margin), float(center+margin)],
    majority_accuracy=float(max(y[test].mean(), 1-y[test].mean())),
    fence_development=float(fence(development)),
    flexibility_outliers=int((raw_flexibility > fence(development)).sum()),
    missing_cells=int(df[numeric].isna().sum().sum()),
    fold_sizes=[[len(f), int(y[f].sum())] for f in folds],
    coefficients=coefficients, debris_groups=debris_groups, seasons=seasons,
    season_analysis=season_analysis)
print("Wilson 95% recall interval:", results["recall_interval"])
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, ensure_ascii=False)
