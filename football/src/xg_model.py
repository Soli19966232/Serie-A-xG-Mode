"""Expected-goals (xG) model on Serie A 2015/16 using StatsBomb open data.

Pipeline: shots.csv -> feature engineering -> grouped cross-validation (by match)
-> out-of-fold xG -> team and player analysis -> figures in results/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GOAL_X, GOAL_Y, POST_LO, POST_HI = 120.0, 40.0, 36.0, 44.0  # StatsBomb pitch is 120 x 80


# ---------- feature engineering ----------
def shot_angle(x, y):
    """Angle (radians) subtended by the goal posts from the shot location."""
    a = np.arctan2(POST_HI - y, GOAL_X - x) - np.arctan2(POST_LO - y, GOAL_X - x)
    return np.abs(a)


def in_triangle(p, a, b, c):
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    neg = d1 < 0 or d2 < 0 or d3 < 0
    pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (neg and pos)


def defenders_features(row):
    shot = (row.x, row.y)
    opp = json.loads(row.opponents_in_frame)
    if not opp:
        return pd.Series({"blockers": np.nan, "nearest_def": np.nan})
    blockers = sum(in_triangle(o, shot, (GOAL_X, POST_LO), (GOAL_X, POST_HI)) for o in opp)
    nearest = min(np.hypot(o[0] - row.x, o[1] - row.y) for o in opp)
    return pd.Series({"blockers": blockers, "nearest_def": nearest})


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["goal"] = (df["outcome"] == "Goal").astype(int)
    df["distance"] = np.hypot(GOAL_X - df.x, GOAL_Y - df.y)
    df["angle"] = shot_angle(df.x, df.y)
    df["log_distance"] = np.log(df.distance + 1)
    df["gk_distance"] = np.hypot(GOAL_X - df.gk_x, GOAL_Y - df.gk_y)
    df[["blockers", "nearest_def"]] = df.apply(defenders_features, axis=1)
    for c in ["under_pressure", "first_time"]:
        df[c] = df[c].astype(int)
    return df


NUM = ["distance", "log_distance", "angle", "under_pressure", "first_time", "gk_distance", "blockers", "nearest_def"]
CAT = ["body_part", "shot_type", "technique", "play_pattern"]


def make_models():
    lr = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(__import__("sklearn.impute", fromlist=["SimpleImputer"]).SimpleImputer(strategy="median"), StandardScaler()), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ]),
        LogisticRegression(max_iter=2000),
    )
    gb = make_pipeline(
        ColumnTransformer([
            ("num", "passthrough", NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ]),
        HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0, random_state=42),
    )
    return {"Logistic regression": lr, "Gradient boosting": gb}


def metrics(y, p):
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "roc_auc": roc_auc_score(y, p)}


def main():
    RESULTS.mkdir(exist_ok=True)
    shots = pd.read_csv(ROOT / "data" / "shots.csv")
    df = build_features(shots)
    print(f"{len(df)} shots, {df.goal.sum()} goals ({df.goal.mean():.1%})")

    X, y, groups = df[NUM + CAT], df["goal"], df["match_id"]
    cv = GroupKFold(n_splits=5)
    oof, rows = {}, []
    for name, model in make_models().items():
        p = np.zeros(len(df))
        for tr, te in cv.split(X, y, groups):
            m = make_models()[name].fit(X.iloc[tr], y.iloc[tr])
            p[te] = m.predict_proba(X.iloc[te])[:, 1]
        oof[name] = p
        rows.append({"model": name, **metrics(y, p)})
    bench = df["sb_xg"].notna()
    rows.append({"model": "StatsBomb xG (benchmark)", **metrics(y[bench], df.loc[bench, "sb_xg"])})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

    best = "Gradient boosting" if table.set_index("model").loc["Gradient boosting", "log_loss"] < table.set_index("model").loc["Logistic regression", "log_loss"] else "Logistic regression"
    df["xg"] = oof[best]
    print("Best model:", best)

    # ---------- calibration ----------
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in oof.items():
        fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", label=name)
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Predicted xG"); ax.set_ylabel("Observed goal rate"); ax.set_title("Calibration (out-of-fold)")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "calibration.png", dpi=150); plt.close(fig)

    # ---------- team analysis ----------
    f = df.groupby("team").agg(xg_for=("xg", "sum"), goals_for=("goal", "sum"), shots_for=("goal", "size"))
    a = df.groupby("opponent").agg(xg_against=("xg", "sum"), goals_against=("goal", "sum"))
    teams = f.join(a).assign(xg_diff=lambda t: t.xg_for - t.xg_against, goal_diff=lambda t: t.goals_for - t.goals_against).round(1).sort_values("xg_diff", ascending=False)
    teams.to_csv(RESULTS / "team_xg_serie_a_2015_16.csv")
    print(teams.to_string())

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(teams.xg_for, teams.goals_for, s=40, color="#1B3A6B")
    lim = [teams.xg_for.min() - 5, teams.xg_for.max() + 5]
    ax.plot(lim, lim, "k--", lw=1)
    for t, r in teams.iterrows():
        ax.annotate(t, (r.xg_for, r.goals_for), fontsize=7, xytext=(3, 3), textcoords="offset points",
                    color="#C00000" if "Atalanta" in t else "black", fontweight="bold" if "Atalanta" in t else "normal")
    ax.set_xlabel("xG for (model)"); ax.set_ylabel("Goals scored"); ax.set_title("Serie A 2015/16: goals vs expected goals")
    fig.tight_layout(); fig.savefig(RESULTS / "team_goals_vs_xg.png", dpi=150); plt.close(fig)

    # ---------- player finishing (non-penalty) ----------
    npdf = df[df.shot_type != "Penalty"]
    pl = npdf.groupby("player").agg(shots=("goal", "size"), goals=("goal", "sum"), xg=("xg", "sum"))
    pl = pl[pl.shots >= 40].assign(goals_minus_xg=lambda t: t.goals - t.xg, xg_per_shot=lambda t: t.xg / t.shots).round(2)
    pl = pl.sort_values("goals_minus_xg", ascending=False)
    pl.to_csv(RESULTS / "player_finishing_npxg.csv")
    top = pd.concat([pl.head(10), pl.tail(10)])[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(top.index, top.goals_minus_xg, color=np.where(top.goals_minus_xg > 0, "#1B3A6B", "#C00000"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Non-penalty goals minus xG (min. 40 shots)"); ax.set_title("Over- and under-performers vs xG, Serie A 2015/16")
    fig.tight_layout(); fig.savefig(RESULTS / "player_over_under_performance.png", dpi=150); plt.close(fig)
    print(pl.head(10).to_string()); print(pl.tail(5).to_string())


if __name__ == "__main__":
    main()
