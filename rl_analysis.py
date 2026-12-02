#!/usr/bin/env python3
import argparse
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, log_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

SEED = 42
GAP = 30             # idle minutes that end a session
BURN_IN = 50         # skip each uploader's first matches
SKILL_WINDOW = 50
MIN_SKILL_PRIOR = 20
RANKED = {"ranked-doubles": 2, "ranked-standard": 3}
FEATURES = ["skill", "game_in_session", "session_minutes_before",
            "prev_result", "streak", "fam_mean", "fam_min", "fam_max", "is_3v3"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load(path):
    df = pd.read_csv(path, encoding="utf-8")
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce", format="ISO8601")
    df = df.dropna(subset=["date"]).drop_duplicates(["replay_id", "uploader_id"])
    df["uploader_id"] = df["uploader_id"].astype(str)
    df["blue"] = df.blue_players.fillna("").str.split(";")
    df["orange"] = df.orange_players.fillna("").str.split(";")
    return df.sort_values(["uploader_id", "date"]).reset_index(drop=True)


def infer_identity(g, thresh=0.85):
    c = Counter()
    for b, o in zip(g.blue, g.orange):
        c.update(set(b) | set(o))
    return {i for i, k in c.items() if i and k / len(g) >= thresh}


def build_uploader(g, me, gap=GAP):
    g = g.copy()
    n = len(g)
    side = []
    for b, o in zip(g.blue, g.orange):
        inb, ino = any(p in me for p in b), any(p in me for p in o)
        side.append("blue" if inb and not ino else "orange" if ino and not inb else None)
    g["side"] = side
    bg, og = g.blue_goals.values, g.orange_goals.values
    win = np.full(n, np.nan)
    for i, s in enumerate(side):
        if s and bg[i] != og[i]:
            win[i] = float((bg[i] > og[i]) == (s == "blue"))
    g["win"] = win
    ranked = g.playlist_id.isin(RANKED).values
    valid = ranked & ~np.isnan(win)

    mins = g.date.diff().dt.total_seconds().div(60).values
    new = np.isnan(mins) | (mins > gap)
    sess = np.cumsum(new)
    g["session_id"] = sess
    g["game_in_session"] = g.groupby(sess).cumcount() + 1
    # date is match end time: stop at previous match's end to avoid leaking this match's length
    start = g.groupby(sess).date.transform("min")
    prev_end = g.groupby(sess).date.shift(1)
    g["session_minutes_before"] = (prev_end - start).dt.total_seconds().div(60).fillna(0)

    streak, pre = 0, np.zeros(n)
    for i in range(n):
        if new[i]:
            streak = 0
        pre[i] = streak
        if valid[i]:
            w = win[i] == 1
            streak = streak + 1 if (streak > 0 and w) else streak - 1 if (streak < 0 and not w) else (1 if w else -1)
        else:
            streak = 0
    g["streak"] = pre
    g["prev_result"] = np.sign(pre)

    # shift(1): skill uses previous matches only
    s = pd.Series(np.where(valid, win, np.nan), index=g.index)
    played = s.dropna()
    roll = played.rolling(SKILL_WINDOW, min_periods=MIN_SKILL_PRIOR).mean().shift(1)
    g["skill"] = roll.reindex(g.index).ffill().where(valid)

    seen = Counter()
    fam_mean, fam_min, fam_max = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, (b, o, sd) in enumerate(zip(g.blue, g.orange, side)):
        if sd is None:
            continue
        mates = [p for p in (b if sd == "blue" else o) if p not in me]
        if mates:
            counts = [seen[p] for p in mates]
            fam_mean[i], fam_min[i], fam_max[i] = np.mean(counts), min(counts), max(counts)
        seen.update(mates)
    g["fam_mean"], g["fam_min"], g["fam_max"] = fam_mean, fam_min, fam_max
    g["pos"] = np.arange(n)
    return g


def build(df, gap=GAP):
    parts, kept, dropped = [], 0, 0
    for u, g in df.groupby("uploader_id"):
        me = infer_identity(g)
        gg = build_uploader(g, me, gap) if me else None
        if gg is None or gg.side.notna().mean() < 0.8:
            dropped += 1
            continue
        kept += 1
        parts.append(gg)
    out = pd.concat(parts, ignore_index=True)
    return out, kept, dropped


def model_frame(feat):
    d = feat[feat.playlist_id.isin(RANKED) & feat.win.notna() & (feat.pos >= BURN_IN)].copy()
    d = d.dropna(subset=["skill", "fam_mean"])
    d["is_3v3"] = (d.playlist_id == "ranked-standard").astype(int)
    d["win"] = d.win.astype(int)
    return d.sort_values(["uploader_id", "date"]).reset_index(drop=True)


def ci_bar(ax, labels, wins, ns, color="#2a6f97"):
    p = wins / ns
    lo, hi = proportion_confint(wins, ns, method="wilson")
    ax.errorbar(range(len(labels)), p, yerr=[p - lo, hi - p], fmt="o-", color=color, capsize=3)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Win rate")


def figures(d, figdir):
    os.makedirs(figdir, exist_ok=True)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    d.groupby("uploader_id").size().sort_values().reset_index(drop=True).plot.bar(ax=ax[0], color="#2a6f97")
    ax[0].set_title("Ranked matches per uploader"); ax[0].set_xticks([]); ax[0].set_xlabel("Uploader")
    pl = d.groupby("playlist_id").win.agg(["mean", "count"])
    ax[1].bar(pl.index, pl["mean"], color="#61a5c2"); ax[1].axhline(0.5, color="gray", ls="--")
    ax[1].set_title("Win rate by playlist"); ax[1].set_ylim(0.4, 0.6)
    for i, (m, c) in enumerate(zip(pl["mean"], pl["count"])):
        ax[1].text(i, m + 0.003, f"n={c}", ha="center")
    ax[2].hist(d.groupby(["uploader_id", "session_id"]).size().clip(upper=40), bins=40, color="#2a6f97")
    ax[2].set_title("Matches per session (capped at 40)"); ax[2].set_xlabel("Matches")
    plt.tight_layout(); plt.savefig(f"{figdir}/01_overview.png", dpi=150); plt.close()

    d = d.copy()
    d["g"] = d.game_in_session.clip(upper=12)
    d["win_adj"] = d.win - d.groupby("uploader_id").win.transform("mean") + d.win.mean()
    t = d.groupby("g").agg(w=("win", "sum"), n=("win", "size"), adj=("win_adj", "mean"))
    labels = [str(i) if i < 12 else "12+" for i in t.index]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ci_bar(ax[0], labels, t.w.values, t.n.values)
    ax[0].set_title("Raw win rate by game number in session"); ax[0].set_xlabel("Game number in session")
    for i, n in enumerate(t.n):
        ax[0].text(i, ax[0].get_ylim()[0], f"{n}", ha="center", fontsize=7, color="gray")
    ax[1].plot(range(len(labels)), t.adj.values, "o-", color="#bc4749")
    ax[1].axhline(d.win.mean(), color="gray", ls="--", lw=1)
    ax[1].set_xticks(range(len(labels))); ax[1].set_xticklabels(labels)
    ax[1].set_title("Same, adjusted for each player's own average"); ax[1].set_xlabel("Game number in session")
    plt.tight_layout(); plt.savefig(f"{figdir}/02_win_by_game_in_session.png", dpi=150); plt.close()

    bins = [-0.1, 0, 4, 19, 99, 1e9]
    names = ["0 (strangers)", "1-4", "5-19", "20-99", "100+"]
    d["fam_bin"] = pd.cut(d.fam_mean, bins=bins, labels=names)
    t = d.groupby("fam_bin", observed=True).agg(w=("win", "sum"), n=("win", "size"))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ci_bar(ax, list(t.index), t.w.values, t.n.values, "#6a994e")
    ax.set_title("Win rate by teammate familiarity\n(mean prior matches together)"); ax.set_xlabel("Prior matches with teammates")
    for i, n in enumerate(t.n):
        ax.text(i, ax.get_ylim()[0], f"n={n}", ha="center", fontsize=8, color="gray")
    plt.tight_layout(); plt.savefig(f"{figdir}/03_win_by_familiarity.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    d["skill_bin"] = pd.qcut(d.skill, 8, duplicates="drop")
    t = d.groupby("skill_bin", observed=True).agg(w=("win", "sum"), n=("win", "size"))
    ci_bar(ax[0], [f"{iv.mid:.2f}" for iv in t.index], t.w.values, t.n.values, "#bc4749")
    ax[0].set_title("Win rate by prior skill (previous win rate)"); ax[0].set_xlabel("Prior win rate (bin midpoint)")
    d["sk"] = d.streak.clip(-4, 4).astype(int)
    t = d.groupby("sk").agg(w=("win", "sum"), n=("win", "size"))
    ci_bar(ax[1], [f"{i:+d}" for i in t.index], t.w.values, t.n.values, "#6a4c93")
    ax[1].set_title("Win rate by current streak entering the match"); ax[1].set_xlabel("Streak (+win / -loss, capped at 4)")
    plt.tight_layout(); plt.savefig(f"{figdir}/04_skill_and_streak.png", dpi=150); plt.close()

    cols = FEATURES + ["win"]
    cm = d[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im); ax.set_title("Feature correlations")
    plt.tight_layout(); plt.savefig(f"{figdir}/05_correlations.png", dpi=150); plt.close()


def fe_logit(d, session_col="game_in_session"):
    d = d.copy()
    d["gis"] = d[session_col].clip(upper=20)
    d["log_fam"] = np.log1p(d.fam_mean)
    m = smf.logit("win ~ C(uploader_id) + skill + gis + log_fam + is_3v3 + prev_result", d).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.uploader_id)[0]})
    return m


def tests(d, feat_raw_df):
    m = fe_logit(d)
    say("\n== Fixed-effects logit (player dummies, cluster-robust SE) ==")
    for k in ["skill", "gis", "log_fam", "is_3v3", "prev_result"]:
        b, se, p = m.params[k], m.bse[k], m.pvalues[k]
        say(f"{k:12s} coef={b:+.4f} (OR={np.exp(b):.3f})  95% CI OR [{np.exp(b - 1.96 * se):.3f}, "
            f"{np.exp(b + 1.96 * se):.3f}]  p={p:.3f}")
    say("gis = game number in session (capped 20): OR per extra game; OR^10 =",
        f"{np.exp(10 * m.params['gis']):.3f}")

    say("\n== Robustness of the two main effects to the model specification ==")
    d2 = d.copy()
    d2["gis"] = d2.game_in_session.clip(upper=20)
    d2["log_fam"] = np.log1p(d2.fam_mean)
    d2["trend"] = d2.groupby("uploader_id").cumcount() / d2.groupby("uploader_id").uploader_id.transform("size")
    grp = {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(d2.uploader_id)[0]}}
    specs = {
        "A full model            ": "win ~ C(uploader_id) + skill + gis + log_fam + is_3v3 + prev_result",
        "B without skill control ": "win ~ C(uploader_id) + gis + log_fam + is_3v3 + prev_result",
        "C plus time trend       ": "win ~ C(uploader_id) + skill + gis + log_fam + is_3v3 + prev_result + trend",
        "D no skill, plus trend  ": "win ~ C(uploader_id) + gis + log_fam + is_3v3 + prev_result + trend",
    }
    for name, f in specs.items():
        mm = smf.logit(f, d2).fit(disp=0, **grp)
        out = f"{name} gis OR/game={np.exp(mm.params['gis']):.4f} (p={mm.pvalues['gis']:.3f})" \
              f" | log_fam OR={np.exp(mm.params['log_fam']):.3f} (p={mm.pvalues['log_fam']:.3f})"
        if "skill" in mm.params:
            out += f" | skill OR={np.exp(mm.params['skill']):.3f}"
        if "trend" in mm.params:
            out += f" | trend OR={np.exp(mm.params['trend']):.3f} (p={mm.pvalues['trend']:.3f})"
        say(out)

    say("\n== Sensitivity of game-in-session effect to the session gap ==")
    rows = []
    for gap in [15, 30, 45, 60, 120]:
        f2, _, _ = build(feat_raw_df, gap)
        d2 = model_frame(f2)
        m2 = fe_logit(d2)
        b, se = m2.params["gis"], m2.bse["gis"]
        rows.append((gap, b, se, m2.pvalues["gis"], len(d2)))
        say(f"gap={gap:3d} min: coef/game={b:+.4f}  OR={np.exp(b):.3f}  p={m2.pvalues['gis']:.3f}  n={len(d2)}")
    return rows


def sensitivity_plot(rows, figdir):
    gaps = [r[0] for r in rows]
    b = np.array([r[1] for r in rows]); se = np.array([r[2] for r in rows])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(gaps, b, yerr=1.96 * se, fmt="o-", capsize=3, color="#2a6f97")
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel("Session gap threshold (minutes)"); ax.set_ylabel("Log-odds change per extra game")
    ax.set_title("Game-in-session effect vs. session definition")
    plt.tight_layout(); plt.savefig(f"{figdir}/06_session_gap_sensitivity.png", dpi=150); plt.close()


def boot_auc(y, p, n=300):
    rng = np.random.default_rng(SEED)
    a = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(a, [2.5, 97.5])


def models(d, figdir):
    d = d.copy()
    d["rank_in_up"] = d.groupby("uploader_id").cumcount() / d.groupby("uploader_id").uploader_id.transform("size")
    tr, te = d[d.rank_in_up < 0.8], d[d.rank_in_up >= 0.8]   # temporal split per player
    for X in (tr, te):
        X["fam_mean"] = np.log1p(X.fam_mean); X["fam_min"] = np.log1p(X.fam_min); X["fam_max"] = np.log1p(X.fam_max)
    Xtr, ytr, Xte, yte = tr[FEATURES], tr.win.values, te[FEATURES], te.win.values
    say(f"\n== Models: train n={len(tr)}, test n={len(te)} (last 20% of each player's matches) ==")
    say(f"Test win rate {yte.mean():.3f}; majority-class accuracy {max(yte.mean(), 1 - yte.mean()):.3f}")
    cv = GroupKFold(n_splits=5)
    groups = tr.uploader_id.values
    specs = {
        "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                          {"max_depth": [4, 8, 12], "min_samples_leaf": [20, 50, 100]}),
        "Gradient Boosting": (HistGradientBoostingClassifier(random_state=SEED),
                              {"learning_rate": [0.03, 0.1], "max_depth": [2, 4], "min_samples_leaf": [50, 100]}),
    }
    out, fitted = {}, {}
    for name, (est, grid) in specs.items():
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(Xtr, ytr, groups=groups)
        p = gs.predict_proba(Xte)[:, 1]
        lo, hi = boot_auc(yte, p)
        out[name] = dict(p=p, auc=roc_auc_score(yte, p), ci=(lo, hi), acc=accuracy_score(yte, p > .5),
                         ll=log_loss(yte, p), brier=brier_score_loss(yte, p), params=gs.best_params_, cv=gs.best_score_)
        fitted[name] = gs.best_estimator_
        say(f"{name:20s} AUC={out[name]['auc']:.3f} [{lo:.3f},{hi:.3f}]  acc={out[name]['acc']:.3f}  "
            f"logloss={out[name]['ll']:.4f}  brier={out[name]['brier']:.4f}  cvAUC={gs.best_score_:.3f}  {gs.best_params_}")
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr[["skill"]], ytr)
    pb = base.predict_proba(Xte[["skill"]])[:, 1]
    say(f"{'Skill-only baseline':20s} AUC={roc_auc_score(yte, pb):.3f}  acc={accuracy_score(yte, pb > .5):.3f}  "
        f"logloss={log_loss(yte, pb):.4f}")
    say(f"{'Constant (train rate)':20s} logloss={log_loss(yte, np.full(len(yte), ytr.mean())):.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, r in out.items():
        fpr, tpr, _ = roc_curve(yte, r["p"]); ax[0].plot(fpr, tpr, label=f"{name} (AUC {r['auc']:.3f})")
        fr, mp = calibration_curve(yte, r["p"], n_bins=8, strategy="quantile"); ax[1].plot(mp, fr, "o-", label=name)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC curves (test set)"); ax[0].legend(fontsize=8)
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[1].plot([0, 1], [0, 1], "k--"); ax[1].set_title("Calibration (test set)")
    ax[1].set_xlabel("Predicted win probability"); ax[1].set_ylabel("Observed win rate"); ax[1].legend(fontsize=8)
    best = max(out, key=lambda k: out[k]["auc"])
    cmx = confusion_matrix(yte, out[best]["p"] > .5)
    ax[2].imshow(cmx, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, cmx[i, j], ha="center", va="center", fontsize=14)
    ax[2].set_xticks([0, 1]); ax[2].set_yticks([0, 1]); ax[2].set_xticklabels(["Loss", "Win"]); ax[2].set_yticklabels(["Loss", "Win"])
    ax[2].set_xlabel("Predicted"); ax[2].set_ylabel("Actual"); ax[2].set_title(f"Confusion matrix: {best}")
    plt.tight_layout(); plt.savefig(f"{figdir}/07_model_evaluation.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    lr = fitted["Logistic Regression"].named_steps["logisticregression"]
    c = pd.Series(lr.coef_[0], index=FEATURES).sort_values()
    ax[0].barh(c.index, c.values, color=["#bc4749" if v < 0 else "#2a6f97" for v in c.values])
    ax[0].set_title("Logistic regression coefficients\n(standardised features)")
    rf = fitted["Random Forest"]
    pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=-1)
    s = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    ax[1].barh(s.index, s.values, xerr=pi.importances_std[[FEATURES.index(i) for i in s.index]], color="#6a994e")
    ax[1].set_title("Random forest permutation importance\n(drop in test AUC)")
    plt.tight_layout(); plt.savefig(f"{figdir}/08_feature_importance.png", dpi=150); plt.close()
    say("\nLR coefficients (standardised):", json.dumps({k: round(v, 3) for k, v in c.items()}))
    say("RF permutation importance (AUC drop):", json.dumps({k: round(v, 4) for k, v in s.items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="matches.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)

    raw = load(a.data)
    say(f"Raw rows: {len(raw)} | uploaders: {raw.uploader_id.nunique()} | "
        f"{raw.date.min():%Y-%m-%d} to {raw.date.max():%Y-%m-%d}")
    feat, kept, dropped = build(raw)
    say(f"Uploaders kept: {kept}, dropped (no stable identity): {dropped}")
    d = model_frame(feat)
    say(f"Modelling rows (ranked 2s/3s, after burn-in): {len(d)} | 2s: {(d.is_3v3 == 0).sum()} | 3s: {(d.is_3v3 == 1).sum()}"
        f" | uploaders: {d.uploader_id.nunique()} | win rate {d.win.mean():.3f}")
    say("\nFeature summary:\n" + d[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(3).to_string())
    d.to_csv(os.path.join(a.out, "features.csv"), index=False, encoding="utf-8")

    figures(d, figdir)
    sens = tests(d, raw)
    sensitivity_plot(sens, figdir)
    models(d, figdir)
    with open(os.path.join(a.out, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))


if __name__ == "__main__":
    main()