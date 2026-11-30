"""Train a pixel classifier from YOUR point labels and report accuracy on held-out TILES.
Usage:  py train_eval.py            (reads data/tiles + data/labels, writes model.joblib + report.md)
Split is by tile (not by point) so the test score isn't inflated by neighbouring pixels.
"""
import json, os, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import joblib
from segment import features

DATA = os.getenv("LZF_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
NAMES = ["grass", "pavement", "water", "trees", "building"]
LANDABLE = {0, 1}


def load():
    td, ld = os.path.join(DATA, "tiles"), os.path.join(DATA, "labels")
    X, y, g = [], [], []
    for f in sorted(os.listdir(ld)) if os.path.isdir(ld) else []:
        n = f[:-5]
        labs = json.load(open(os.path.join(ld, f)))
        tp = os.path.join(td, n + ".npy")
        if not labs or not os.path.exists(tp):
            continue
        F = features(np.load(tp))
        for yy, xx, c in labs:
            X.append(F[yy, xx]); y.append(c); g.append(n)
    return np.array(X), np.array(y), np.array(g)


def main(model_path=None, report_path=None, seed=0):
    here = os.path.dirname(os.path.abspath(__file__))
    model_path = model_path or os.path.join(here, "model.joblib")
    report_path = report_path or os.path.join(here, "..", "report.md")
    X, y, g = load()
    if len(y) < 50:
        sys.exit(f"Only {len(y)} labeled points. Label more (aim for 300+, ideally 500) at /label first.")
    tiles = np.unique(g); rng = np.random.default_rng(seed); rng.shuffle(tiles)
    n_test = max(1, int(round(0.3 * len(tiles)))); test_t = set(tiles[:n_test])
    te = np.array([t in test_t for t in g])
    if len(np.unique(y[~te])) < 2 or te.sum() < 10:
        sys.exit("Need more tiles/labels for a train/test split. Label more tiles.")
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=seed, class_weight="balanced")
    clf.fit(X[~te], y[~te]); pred = clf.predict(X[te]); yt = y[te]
    acc = float((pred == yt).mean())
    labels = sorted(set(yt) | set(pred))
    p, r, f1, s = precision_recall_fscore_support(yt, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, pred, labels=labels)
    t_l, p_l = np.isin(yt, list(LANDABLE)), np.isin(pred, list(LANDABLE))
    tp = (t_l & p_l).sum(); fp = (~t_l & p_l).sum(); fn = (t_l & ~p_l).sum()
    lp, lr = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    lines = ["# Accuracy report (held-out tiles)", "",
             f"- Labeled points: {len(y)} from {len(tiles)} tiles; test: {te.sum()} points from {n_test} held-out tiles",
             f"- Overall pixel-class accuracy: **{acc:.3f}**",
             f"- **Landable surface (grass/pavement) precision: {lp:.3f}, recall: {lr:.3f}**",
             "  - precision = of pixels we call landable, how many truly are (the safety-critical number)", "",
             "| class | precision | recall | support |", "|---|---|---|---|"]
    for i, l in enumerate(labels):
        lines.append(f"| {NAMES[l]} | {p[i]:.3f} | {r[i]:.3f} | {int(s[i])} |")
    lines += ["", "Confusion matrix (rows=true, cols=pred): " + str([NAMES[l] for l in labels]), "```", str(cm), "```",
              "", "Caveat: point labels are sampled, hand-made by the team; small test set -> wide uncertainty (+/- several %)."]
    clf.fit(X, y)  # final model uses all labels
    joblib.dump(clf, model_path)
    open(report_path, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
