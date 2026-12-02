import argparse
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

GAP = 30        # idle minutes that end a session
BURN_IN = 50    # skip each uploader's first matches
RANKED = ["ranked-doubles", "ranked-standard"]
FEATURES = ["skill", "game_in_session", "session_minutes_before", "prev_result",
            "streak", "fam_mean", "fam_min", "fam_max", "is_3v3"]
log = []


def say(text=""):
    print(text, flush=True)
    log.append(str(text))


def load(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce", format="ISO8601")
    df = df.dropna(subset=["date"]).drop_duplicates(["replay_id", "uploader_id"])
    df["uploader_id"] = df["uploader_id"].astype(str)
    df["blue"] = df.blue_players.fillna("").str.split(";")
    df["orange"] = df.orange_players.fillna("").str.split(";")
    return df.sort_values(["uploader_id", "date"]).reset_index(drop=True)


def find_me(g, thresh=0.85):
    counts = Counter()
    for b, o in zip(g.blue, g.orange):
        counts.update(set(b) | set(o))
    return {p for p, c in counts.items() if p and c / len(g) >= thresh}


def uploader_features(g, me, gap):
    g = g.copy()
    n = len(g)

    # which team the uploader was on, and whether they won
    side = []
    for b, o in zip(g.blue, g.orange):
        in_blue, in_orange = any(p in me for p in b), any(p in me for p in o)
        side.append("blue" if in_blue and not in_orange else "orange" if in_orange and not in_blue else None)
    g["side"] = side
    win = np.full(n, np.nan)
    for i, s in enumerate(side):
        bg, og = g.blue_goals.iloc[i], g.orange_goals.iloc[i]
        if s and bg != og:
            win[i] = float((bg > og) == (s == "blue"))
    g["win"] = win
    valid = g.playlist_id.isin(RANKED).values & ~np.isnan(win)

    # sessions
    mins = g.date.diff().dt.total_seconds().div(60).values
    new_session = np.isnan(mins) | (mins > gap)
    sess = np.cumsum(new_session)
    g["session_id"] = sess
    g["game_in_session"] = g.groupby(sess).cumcount() + 1
    # dates are match end times, so stop at the previous match's end
    start = g.groupby(sess).date.transform("min")
    prev_end = g.groupby(sess).date.shift(1)
    g["session_minutes_before"] = (prev_end - start).dt.total_seconds().div(60).fillna(0)

    # win/loss streak going into each match
    streak, before = 0, np.zeros(n)
    for i in range(n):
        if new_session[i]:
            streak = 0
        before[i] = streak
        if not valid[i]:
            streak = 0
        elif win[i] == 1:
            streak = streak + 1 if streak > 0 else 1
        else:
            streak = streak - 1 if streak < 0 else -1
    g["streak"] = before
    g["prev_result"] = np.sign(before)

    # skill = win rate over previous 50 ranked matches (shift so it excludes this match)
    ranked_results = pd.Series(np.where(valid, win, np.nan), index=g.index).dropna()
    skill = ranked_results.rolling(50, min_periods=20).mean().shift(1)
    g["skill"] = skill.reindex(g.index).ffill().where(valid)

    # how many times the uploader played with each current teammate before
    seen = Counter()
    fam = np.full((n, 3), np.nan)
    for i, (b, o, s) in enumerate(zip(g.blue, g.orange, side)):
        if s is None:
            continue
        mates = [p for p in (b if s == "blue" else o) if p not in me]
        if mates:
            c = [seen[p] for p in mates]
            fam[i] = [np.mean(c), min(c), max(c)]
        seen.update(mates)
    g["fam_mean"], g["fam_min"], g["fam_max"] = fam.T
    g["pos"] = np.arange(n)
    return g


def build(df, gap=GAP):
    parts, dropped = [], 0
    for _, g in df.groupby("uploader_id"):
        me = find_me(g)
        if me:
            g = uploader_features(g, me, gap)
        if not me or g.side.notna().mean() < 0.8:
            dropped += 1
            continue
        parts.append(g)
    return pd.concat(parts, ignore_index=True), len(parts), dropped


def model_frame(feat):
    d = feat[feat.playlist_id.isin(RANKED) & feat.win.notna() & (feat.pos >= BURN_IN)].copy()
    d = d.dropna(subset=["skill", "fam_mean"])
    d["is_3v3"] = (d.playlist_id == "ranked-standard").astype(int)
    d["win"] = d.win.astype(int)
    return d.sort_values(["uploader_id", "date"]).reset_index(drop=True)


def fit_logit(d, formula):
    d = d.copy()
    d["gis"] = d.game_in_session.clip(upper=20)
    d["log_fam"] = np.log1p(d.fam_mean)
    d["trend"] = d.groupby("uploader_id").cumcount() / d.groupby("uploader_id").uploader_id.transform("size")
    return smf.logit(formula, d).fit(disp=0, cov_type="cluster",
                                     cov_kwds={"groups": pd.factorize(d.uploader_id)[0]})


def regression(d, raw):
    base = "win ~ C(uploader_id) + skill + gis + log_fam + is_3v3 + prev_result"
    m = fit_logit(d, base)
    say("\n== Fixed-effects logit (player dummies, cluster-robust SE) ==")
    for k in ["skill", "gis", "log_fam", "is_3v3", "prev_result"]:
        b, se = m.params[k], m.bse[k]
        say(f"{k:12s} coef={b:+.4f} (OR={np.exp(b):.3f})  95% CI OR "
            f"[{np.exp(b - 1.96 * se):.3f}, {np.exp(b + 1.96 * se):.3f}]  p={m.pvalues[k]:.3f}")

    say("\n== Robustness to model specification ==")
    specs = {"full model": base,
             "no skill": base.replace(" + skill", ""),
             "plus time trend": base + " + trend"}
    for name, f in specs.items():
        mm = fit_logit(d, f)
        say(f"{name:16s} gis OR={np.exp(mm.params['gis']):.4f} (p={mm.pvalues['gis']:.3f})"
            f" | log_fam OR={np.exp(mm.params['log_fam']):.3f} (p={mm.pvalues['log_fam']:.3f})")

    say("\n== Game-in-session effect vs. session gap ==")
    for gap in [15, 30, 45, 60, 120]:
        d2 = model_frame(build(raw, gap)[0])
        m2 = fit_logit(d2, base)
        b = m2.params["gis"]
        say(f"gap={gap:3d} min: coef/game={b:+.4f}  OR={np.exp(b):.3f}  p={m2.pvalues['gis']:.3f}")


def plot(d, outdir):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = [
        (d.game_in_session.clip(upper=12), "Game number in session (12 = 12+)"),
        (pd.cut(d.fam_mean, [-0.1, 0, 4, 19, 99, 1e9], labels=["0", "1-4", "5-19", "20-99", "100+"]),
         "Prior matches with teammates"),
        (d.streak.clip(-4, 4).astype(int), "Streak entering the match"),
    ]
    for a, (x, label) in zip(ax, panels):
        t = d.groupby(x, observed=True).win.agg(["sum", "count"])
        p = t["sum"] / t["count"]
        lo, hi = proportion_confint(t["sum"], t["count"], method="wilson")
        a.errorbar(range(len(t)), p, yerr=[p - lo, hi - p], fmt="o-", capsize=3)
        a.axhline(0.5, color="gray", ls="--")
        a.set_xticks(range(len(t)))
        a.set_xticklabels(t.index)
        a.set_xlabel(label)
        a.set_ylabel("Win rate")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "win_rate_plots.png"), dpi=150)
    plt.close()


def models(d):
    d = d.copy()
    pos = d.groupby("uploader_id").cumcount() / d.groupby("uploader_id").uploader_id.transform("size")
    for c in ["fam_mean", "fam_min", "fam_max"]:
        d[c] = np.log1p(d[c])
    train, test = d[pos < 0.8], d[pos >= 0.8]   # last 20% of each player's matches is the test set
    Xtr, ytr, Xte, yte = train[FEATURES], train.win.values, test[FEATURES], test.win.values
    say(f"\n== Models: train n={len(train)}, test n={len(test)} ==")
    say(f"Test win rate {yte.mean():.3f}; majority-class accuracy {max(yte.mean(), 1 - yte.mean()):.3f}")

    candidates = {
        "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                          {"max_depth": [4, 8, 12], "min_samples_leaf": [20, 50, 100]}),
        "Gradient Boosting": (HistGradientBoostingClassifier(random_state=42),
                              {"learning_rate": [0.03, 0.1], "max_depth": [2, 4], "min_samples_leaf": [50, 100]}),
    }
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=GroupKFold(n_splits=5), n_jobs=-1)
        search.fit(Xtr, ytr, groups=train.uploader_id.values)
        p = search.predict_proba(Xte)[:, 1]
        say(f"{name:20s} AUC={roc_auc_score(yte, p):.3f}  acc={accuracy_score(yte, p > .5):.3f}  "
            f"logloss={log_loss(yte, p):.4f}  cvAUC={search.best_score_:.3f}")
    say(f"{'Constant (train rate)':20s} logloss={log_loss(yte, np.full(len(yte), ytr.mean())):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="matches.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = load(args.data)
    say(f"Raw rows: {len(raw)} | uploaders: {raw.uploader_id.nunique()} | "
        f"{raw.date.min():%Y-%m-%d} to {raw.date.max():%Y-%m-%d}")
    feat, kept, dropped = build(raw)
    say(f"Uploaders kept: {kept}, dropped (no stable identity): {dropped}")
    d = model_frame(feat)
    say(f"Modelling rows: {len(d)} | 2s: {(d.is_3v3 == 0).sum()} | 3s: {(d.is_3v3 == 1).sum()}"
        f" | win rate {d.win.mean():.3f}")
    say("\nFeature summary:\n" + d[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(3).to_string())
    d.to_csv(os.path.join(args.out, "features.csv"), index=False)

    plot(d, args.out)
    regression(d, raw)
    models(d)
    with open(os.path.join(args.out, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))


if __name__ == "__main__":
    main()