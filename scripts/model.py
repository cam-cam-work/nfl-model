"""NFL game-outcome model: pre-game features only.
Usage: python3 -I model.py <data_dir> <out_dir>
"""
import sys, glob, json, math
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss

DATA, OUT = sys.argv[1], sys.argv[2]
START = int(sys.argv[3]) if len(sys.argv) > 3 else 2017   # first season the model learns from
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# ---------- load ----------
g = pd.read_csv(f"{DATA}/games.csv")
for c in ("home_team", "away_team"):
    g[c] = g[c].replace(FIX)
g["played"] = g.home_score.notna()
g["margin"] = g.home_score - g.away_score
g = g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)

# ---------- Elo (from 1999 so ratings are warmed up by 2017) ----------
K, HFA, MEAN = 20.0, 45.0, 1505.0
elo, last_season = {}, {}
eh, ea = [], []
for r in g.itertuples():
    for t in (r.home_team, r.away_team):
        if t not in elo:
            elo[t] = MEAN
        if last_season.get(t) not in (None, r.season):
            elo[t] = MEAN + (elo[t] - MEAN) * (2 / 3)
        last_season[t] = r.season
    h, a = elo[r.home_team], elo[r.away_team]
    eh.append(h); ea.append(a)
    if r.played:
        hfa = 0 if r.location == "Neutral" else HFA
        d = h + hfa - a
        exp = 1 / (1 + 10 ** (-d / 400))
        res = 1 if r.margin > 0 else (0 if r.margin < 0 else 0.5)
        mult = math.log(abs(r.margin) + 1) * 2.2 / ((d if res == 1 else -d) * 0.001 + 2.2)
        ch = K * mult * (res - exp)
        elo[r.home_team] += ch; elo[r.away_team] -= ch
g["elo_h"], g["elo_a"] = eh, ea
g["neutral"] = (g.location == "Neutral").astype(int)
g["elo_diff"] = g.elo_h - g.elo_a + np.where(g.neutral == 1, 0, HFA)

# ---------- team game logs -> rolling pre-game form ----------
s = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{DATA}/stats_*.csv"))])
s["team"] = s.team.replace(FIX)
s["off_epa"] = s.passing_epa.fillna(0) + s.rushing_epa.fillna(0)
s["giveaways"] = (s.passing_interceptions.fillna(0) + s.sack_fumbles_lost.fillna(0)
                  + s.rushing_fumbles_lost.fillna(0) + s.receiving_fumbles_lost.fillna(0))
s["yards"] = s.passing_yards.fillna(0) + s.rushing_yards.fillna(0)
RAW = ["attempts", "passing_yards", "sacks_suffered", "sack_yards_lost", "carries", "rushing_yards"]
s[RAW] = s[RAW].fillna(0)
s = s[["game_id", "team", "passing_epa", "rushing_epa", "off_epa", "giveaways", "yards"] + RAW].copy()

long = pd.concat([
    g[["game_id", "season", "week", "gameday", "played"]].assign(team=g.home_team, opp=g.away_team, pf=g.home_score, pa=g.away_score, is_home=1, qb=g.home_qb_name),
    g[["game_id", "season", "week", "gameday", "played"]].assign(team=g.away_team, opp=g.home_team, pf=g.away_score, pa=g.home_score, is_home=0, qb=g.away_qb_name),
])
long = long[long.season >= START - 1].merge(s, on=["game_id", "team"], how="left")
opp = s.rename(columns={"team": "opp", "passing_epa": "d_pass_epa", "rushing_epa": "d_rush_epa",
                        "off_epa": "def_epa", "giveaways": "takeaways", "yards": "yards_allowed",
                        **{c: "x_" + c for c in RAW}})
long = long.merge(opp, on=["game_id", "opp"], how="left")
long["pt_margin"] = long.pf - long.pa
long = long.sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)

FORM = ["pf", "pa", "pt_margin", "passing_epa", "rushing_epa", "off_epa", "def_epa",
        "d_pass_epa", "d_rush_epa", "giveaways", "takeaways", "yards", "yards_allowed"]
for c in FORM:
    # exponentially weighted average of PRIOR games only (shift 1 => no look-ahead)
    long["f_" + c] = long.groupby("team")[c].transform(lambda x: x.shift(1).ewm(halflife=6, min_periods=3, ignore_na=True).mean())
long["games_prior"] = long.groupby(["team", "season"]).cumcount()

# ---------- v3: scoring by quarter and half (prior games only) ----------
_q = pd.read_csv(f"{DATA}/quarters.csv").set_index("game_id")
for q in (1, 2, 3, 4):
    hq, aq = long.game_id.map(_q[f"h_q{q}"]), long.game_id.map(_q[f"a_q{q}"])
    long[f"q{q}_pf"] = np.where(long.is_home == 1, hq, aq)
    long[f"q{q}_pa"] = np.where(long.is_home == 1, aq, hq)
    long[f"q{q}_margin"] = long[f"q{q}_pf"] - long[f"q{q}_pa"]
long["h1_margin"] = long.q1_margin + long.q2_margin
long["h2_margin"] = long.q3_margin + long.q4_margin
QTR = ["q1_margin", "q2_margin", "q3_margin", "q4_margin", "h1_margin", "h2_margin"]
QTR_ALL = QTR + [f"q{q}_{x}" for q in (1, 2, 3, 4) for x in ("pf", "pa")]
for c in QTR_ALL:
    long["f_" + c] = long.groupby("team")[c].transform(lambda x: x.shift(1).ewm(halflife=6, min_periods=3, ignore_na=True).mean())
QTRF = ["f_" + c for c in QTR]

# ---------- v2: pass vs run, offence and defence (rates from prior games only) ----------
def ew(col):
    return long.groupby("team")[col].transform(lambda x: x.shift(1).ewm(halflife=6, min_periods=3, ignore_na=True).mean())
for pre, src in (("o_", ""), ("x_", "x_")):
    e = {c: ew(src + c) for c in RAW}
    drop = e["attempts"] + e["sacks_suffered"]
    long[pre + "ny_att"] = (e["passing_yards"] - e["sack_yards_lost"]) / drop      # net yards per pass play
    long[pre + "yd_car"] = e["rushing_yards"] / e["carries"]                        # yards per carry
    long[pre + "sack_rate"] = e["sacks_suffered"] / drop
    long[pre + "pass_share"] = drop / (drop + e["carries"])
PASSRUN = ["o_ny_att", "o_yd_car", "o_sack_rate", "x_ny_att", "x_yd_car", "x_sack_rate"]

# ---------- v2: strength of schedule (opponents' pre-game ratings, prior games only) ----------
_e = g.set_index("game_id")
long["opp_elo"] = np.where(long.is_home == 1, long.game_id.map(_e.elo_a), long.game_id.map(_e.elo_h))
long["opp_elo_p"] = long.opp_elo.where(long.played)
long["sos_recent"] = long.groupby("team").opp_elo_p.transform(lambda x: x.shift(1).ewm(halflife=6, min_periods=3, ignore_na=True).mean()) - MEAN
long["sos_season"] = long.groupby(["team", "season"]).opp_elo_p.transform(lambda x: x.shift(1).expanding().mean()) - MEAN
long["adj_margin"] = long.pt_margin + (long.opp_elo - MEAN) / 25
long["f_adj_margin"] = long.groupby("team").adj_margin.transform(lambda x: x.shift(1).ewm(halflife=6, min_periods=3, ignore_na=True).mean())
SOSF = ["sos_recent", "sos_season", "f_adj_margin"]

# ---------- quarterback value: prior starts only ----------
long = long.sort_values(["gameday", "game_id"]).reset_index(drop=True)
REPL = long.passing_epa.quantile(0.25)  # replacement-level passing game
hist, team_last_qb, qb_val, qb_n, qb_chg = {}, {}, [], [], []
for r in long.itertuples():
    q = r.qb if isinstance(r.qb, str) else None
    past = hist.get(q, [])[-16:] if q else []
    qb_val.append((sum(past) + 4 * REPL) / (len(past) + 4))
    qb_n.append(len(hist.get(q, [])) if q else 0)
    prev = team_last_qb.get(r.team)
    qb_chg.append(int(bool(q) and prev is not None and prev != q))
    if r.played and q and not pd.isna(r.passing_epa):
        hist.setdefault(q, []).append(r.passing_epa)
        team_last_qb[r.team] = q
long["qb_val"], long["qb_starts"], long["qb_change"] = qb_val, np.log1p(qb_n), qb_chg

# ---------- injuries: final report before the game ----------
inj = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{DATA}/inj_*.csv"))])
inj["team"] = inj.team.replace(FIX)
inj["out"] = inj.report_status.isin(["Out", "Doubtful"]).astype(int)
inj["quest"] = (inj.report_status == "Questionable").astype(int)
pos = inj.position.fillna("")
inj["out_qb"] = inj.out * (pos == "QB")
inj["out_ol"] = inj.out * pos.isin(["T", "G", "C", "OL", "OT", "OG"])
inj["out_skill"] = inj.out * pos.isin(["WR", "TE", "RB", "FB"])
inj["out_def"] = inj.out * pos.isin(["DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB", "CB", "S", "FS", "SS", "DB"])
INJ = ["out", "quest", "out_qb", "out_ol", "out_skill", "out_def"]
iw = inj.groupby(["season", "week", "team"])[INJ].sum().reset_index()
iw.columns = ["season", "week", "team"] + ["inj_" + c for c in INJ]
long = long.merge(iw, on=["season", "week", "team"], how="left")
for c in INJ:
    long["inj_" + c] = long["inj_" + c].fillna(0)

# ---------- v4: starting players (built by players.py, prior games only) ----------
_pl = pd.read_csv(f"{DATA}/players.csv")
QBS = ["qb_cmp_pct", "qb_ypa", "qb_td_rate", "qb_int_rate", "qb_sack_rate", "qb_epa_db", "qb_pass_ypg", "qb_rush_ypg"]
SKILL = ["top_rush_ypg", "top_rec_ypg", "top3_rec_ypg"]
OUTP = ["out_skill_yards", "out_def_prod"]
long = long.merge(_pl[["game_id", "team"] + QBS + SKILL + OUTP], on=["game_id", "team"], how="left")

# ---------- game-level matrix (home minus away) ----------
TEAMF = ["f_" + c for c in FORM] + ["qb_val", "qb_starts", "qb_change"] + ["inj_" + c for c in INJ] + PASSRUN + SOSF + ["o_pass_share"] + QTRF + QBS + SKILL + OUTP
H = long[long.is_home == 1].set_index("game_id")[TEAMF]
A = long[long.is_home == 0].set_index("game_id")[TEAMF]
d = (H - A).add_prefix("d_")
# matchups: each offence's strength times the opposing defence's weakness (standardised)
_all = pd.concat([H, A])
def zz(df, c):
    return (df[c] - _all[c].mean()) / _all[c].std()
d["mx_pass"] = zz(H, "o_ny_att") * zz(A, "x_ny_att") - zz(A, "o_ny_att") * zz(H, "x_ny_att")
d["mx_run"] = zz(H, "o_yd_car") * zz(A, "x_yd_car") - zz(A, "o_yd_car") * zz(H, "x_yd_car")
d = d.reset_index()
d = d.merge((H["qb_change"] + A["qb_change"]).rename("any_qb_change").reset_index(), on="game_id")
m = g[g.season >= START].merge(d, on="game_id", how="left")
m["rest_diff"] = m.home_rest - m.away_rest
m["indoor"] = m.roof.isin(["dome", "closed"]).astype(int)
m["temp_f"] = np.where(m.indoor == 1, 70, m.temp)
m["wind_f"] = np.where(m.indoor == 1, 0, m.wind)
m["wx_known"] = m.temp_f.notna().astype(int)
m["temp_f"] = m.temp_f.fillna(55); m["wind_f"] = m.wind_f.fillna(8)
m["cold"] = (m.temp_f < 35).astype(int); m["windy"] = (m.wind_f >= 15).astype(int)
m["is_post"] = (m.game_type != "REG").astype(int)
m["home_win"] = (m.margin > 0).astype(int)

BASE = ["elo_diff", "neutral"]
FORMF = ["d_f_" + c for c in ["pt_margin", "off_epa", "def_epa", "passing_epa", "rushing_epa", "d_pass_epa", "d_rush_epa", "giveaways", "takeaways"]]
CTX = ["rest_diff", "div_game", "is_post"]
QB = ["d_qb_val", "d_qb_starts", "d_qb_change"]
INJF = ["d_inj_out", "d_inj_quest", "d_inj_out_qb", "d_inj_out_ol", "d_inj_out_skill", "d_inj_out_def"]
WX = ["indoor", "temp_f", "wind_f", "cold", "windy"]
SETS = {
    "Elo only": BASE,
    "+ team form": BASE + FORMF + CTX,
    "+ quarterback": BASE + FORMF + CTX + QB,
    "+ injuries": BASE + FORMF + CTX + QB + INJF,
    "+ weather (v1 model)": BASE + FORMF + CTX + QB + INJF + WX,
}
V1 = SETS["+ weather (v1 model)"]
PRF = ["d_" + c for c in PASSRUN] + ["mx_pass", "mx_run"]
SOSD = ["d_" + c for c in SOSF]
SETS["+ pass/run detail"] = V1 + PRF
SETS["+ schedule strength (v2 model)"] = V1 + PRF + SOSD
V2 = SETS["+ schedule strength (v2 model)"]
SETS["+ halves only"] = V2 + ["d_f_h1_margin", "d_f_h2_margin"]
SETS["+ quarters and halves (v3 model)"] = V2 + ["d_" + c for c in QTRF]
V3 = SETS["+ quarters and halves (v3 model)"]
SETS["+ starting QB stats"] = V3 + ["d_" + c for c in QBS]
SETS["+ starting RB and receivers"] = V3 + ["d_" + c for c in QBS + SKILL]
SETS["+ starters out, weighted (v4 model)"] = V3 + ["d_" + c for c in QBS + SKILL + OUTP]
SETS["v2 + starters (no quarters)"] = V2 + ["d_" + c for c in QBS + SKILL + OUTP]
V4 = SETS["+ starters out, weighted (v4 model)"]
# v5: pruned. One input per idea instead of several overlapping ones.
PRUNED = ["elo_diff", "neutral",            # team strength (already opponent-adjusted) and home field
          "d_f_pt_margin",                   # recent form
          "d_qb_val", "d_qb_starts", "d_qb_change", "d_qb_ypa", "d_qb_rush_ypg",   # starting quarterback
          "d_o_sack_rate",                   # pass protection
          "d_inj_out", "d_out_skill_yards",  # injuries: how many are out, and how much production they carried
          "rest_diff"]
SETS["pruned (v5 model, 12 inputs)"] = PRUNED
FULL = PRUNED
ALLF = sorted({c for v in SETS.values() for c in v})
m[ALLF] = m[ALLF].fillna(0)
done = m[m.played].copy()
SD = 13.5

def fit_predict(train, test, cols, kind="ridge"):
    if kind == "ridge":
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20)))
    else:
        mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=250, l2_regularization=1.0, random_state=0)
    mdl.fit(train[cols], train.margin)
    sd = float(np.std(train.margin - mdl.predict(train[cols])))
    pm = mdl.predict(test[cols])
    return pm, norm.cdf(pm / sd), mdl, sd

def score(test, pm, p):
    t = test[test.margin != 0]; k = (test.margin != 0).values
    return dict(n=int(k.sum()), acc=float(((p[k] > .5) == (t.margin > 0)).mean()),
                logloss=float(log_loss(t.home_win, np.clip(p[k], 1e-6, 1 - 1e-6), labels=[0, 1])),
                brier=float(brier_score_loss(t.home_win, p[k])), mae=float(np.abs(test.margin - pm).mean()))

# ---------- walk-forward test: train on all earlier seasons ----------
results, rows = {}, []
TEST = [2024, 2025, 2026]
preds = {name: [] for name in list(SETS) + ["v5 model (boosted trees)", "Betting line", "Home team always"]}
for S in TEST:
    tr, te = done[done.season < S], done[done.season == S]
    for name, cols in SETS.items():
        pm, p, _, _ = fit_predict(tr, te, cols)
        preds[name].append(te.assign(pm=pm, p=p)[["game_id", "season", "margin", "home_win", "pm", "p"]])
    pm, p, _, _ = fit_predict(tr, te, FULL, "gbm")
    preds["v5 model (boosted trees)"].append(te.assign(pm=pm, p=p)[["game_id", "season", "margin", "home_win", "pm", "p"]])
    pm = te.spread_line.fillna(0).values
    preds["Betting line"].append(te.assign(pm=pm, p=norm.cdf(pm / SD))[["game_id", "season", "margin", "home_win", "pm", "p"]])
    hm = float(tr.margin.mean())
    preds["Home team always"].append(te.assign(pm=hm, p=norm.cdf(hm / SD))[["game_id", "season", "margin", "home_win", "pm", "p"]])
for name, parts in preds.items():
    allp = pd.concat(parts)
    results[name] = {"all": score(allp, allp.pm.values, allp.p.values)}
    for S in TEST:
        x = allp[allp.season == S]
        results[name][str(S)] = score(x, x.pm.values, x.p.values)

# agreement with the market + calibration of the full model
fm = pd.concat(preds["pruned (v5 model, 12 inputs)"]).merge(done[["game_id", "spread_line"]], on="game_id")
fm = fm[fm.margin != 0]
agree = ((fm.pm > 0) == (fm.spread_line > 0))
results["_agreement"] = dict(share_agree=float(agree.mean()), acc_when_agree=float(((fm.pm > 0) == (fm.margin > 0))[agree].mean()),
                             n_disagree=int((~agree).sum()), model_acc_when_disagree=float(((fm.pm > 0) == (fm.margin > 0))[~agree].mean()))
fm["conf"] = np.maximum(fm.p, 1 - fm.p); fm["hit"] = ((fm.p > .5) == (fm.margin > 0))
bins = pd.cut(fm.conf, [0.5, 0.55, 0.6, 0.7, 0.8, 1.0])
results["_calibration"] = [dict(bucket=str(b), n=int(x.shape[0]), avg_conf=float(x.conf.mean()), hit_rate=float(x.hit.mean())) for b, x in fm.groupby(bins, observed=True)]

# ---------- final model on everything played; predict upcoming ----------
pm, p, mdl, sd = fit_predict(done, m[~m.played], FULL)
coef = dict(zip(FULL, mdl[-1].coef_.round(3).tolist()))
up = m[~m.played].assign(pred_margin=pm, home_win_prob=p)
nxt = up[up.week == up.week.min()].copy()
nxt["market_home_prob"] = norm.cdf(nxt.spread_line / SD)
cols = ["game_id", "espn", "season", "week", "gameday", "gametime", "location", "away_team", "home_team", "pred_margin", "home_win_prob", "spread_line", "market_home_prob", "any_qb_change",
        "elo_h", "elo_a", "roof", "away_qb_name", "home_qb_name", "d_qb_val", "d_inj_out", "rest_diff", "d_f_pt_margin", "wx_known"]
nxt[cols].to_csv(f"{OUT}/predictions_next_week.csv", index=False)
json.dump({"results": results, "coef_standardized": coef, "resid_sd": sd, "train_games": int(done.shape[0]),
           "alpha": float(mdl[-1].alpha_)}, open(f"{OUT}/report.json", "w"), indent=1)

print(f"trained on {done.shape[0]} games; residual sd {sd:.1f}")
print(f"{'model':30s} {'n':>4s} {'acc':>6s} {'logloss':>8s} {'brier':>6s} {'MAE':>6s} | 2024   2025   2026")
for name, r in results.items():
    if name.startswith("_"): continue
    a = r["all"]
    print(f"{name:30s} {a['n']:4d} {a['acc']:6.3f} {a['logloss']:8.4f} {a['brier']:6.4f} {a['mae']:6.2f} | " + "  ".join(f"{r[str(S)]['acc']:.3f}" for S in TEST))
print(json.dumps(results["_agreement"])); print(json.dumps(results["_calibration"]))
print("standardized coefficients (points of margin per 1 sd):"); print(json.dumps(dict(sorted(coef.items(), key=lambda kv: -abs(kv[1])))))
pd.set_option("display.width", 250)
print(nxt[["gameday", "away_team", "home_team", "pred_margin", "home_win_prob", "spread_line", "market_home_prob", "d_inj_out", "d_qb_val"]].round(3).to_string(index=False))

# ---------- league and team scoring profile by quarter (for reporting) ----------
cur = long[(long.season == g[g.played].season.max()) & long.played]
prof = cur.groupby("team")[[f"q{q}_pf" for q in (1, 2, 3, 4)] + [f"q{q}_pa" for q in (1, 2, 3, 4)]].mean().round(1)
prof["best_q"] = prof[[f"q{q}_pf" for q in (1, 2, 3, 4)]].idxmax(axis=1).str[:2].str.upper()
prof["h1_pf"] = prof.q1_pf + prof.q2_pf; prof["h2_pf"] = prof.q3_pf + prof.q4_pf
prof["best_half"] = np.where(prof.h1_pf >= prof.h2_pf, "1st", "2nd")
prof.to_csv(f"{OUT}/quarter_profile.csv")
print("best scoring quarter counts:", prof.best_q.value_counts().to_dict(), "| best half:", prof.best_half.value_counts().to_dict())
print(coef)
a = pd.concat(preds["pruned (v5 model, 12 inputs)"]).merge(done[["game_id", "spread_line"]], on="game_id"); a = a[a.margin != 0]
for wgt in (0.25, 0.5): print("blend model weight", wgt, "acc", round(float((((wgt * a.pm + (1 - wgt) * a.spread_line) > 0) == (a.margin > 0)).mean()), 3))
