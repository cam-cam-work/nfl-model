"""Predicted total points for each upcoming game, with rain and snow as an input.
Usage: python scripts/totals.py <data_dir> <out_dir>     -> <out_dir>/totals.csv and totals_report.json
The winners model is untouched; this is a separate estimate that reuses its team and quarterback inputs.
History: a game counts as wet when the official game weather note mentions rain or snow (outdoor games only).
Upcoming: the forecast chance of rain or snow at kickoff is used as a fraction (60% chance = 0.6 of the wet-game effect),
          because a forecast is less certain than the recorded weather the history is built on."""
import sys, os, io, glob, json, runpy, tempfile, contextlib, warnings, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
D, OUT = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv; sys.argv = ["model.py", D, tempfile.mkdtemp()]          # rebuild the model's inputs without touching its saved output
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path(os.path.join(here, "model.py"))
sys.argv = argv
m, long = G["m"].copy(), G["long"].copy()
T = [c for c in ["f_pf", "f_pa", "f_off_epa", "f_def_epa", "qb_val", "qb_ypa", "o_ny_att", "x_ny_att", "o_yd_car", "x_yd_car", "o_pass_share",
                 "o_sack_rate", "f_giveaways", "inj_out", "out_skill_yards"] if c in long.columns]
Hm = long[long.is_home == 1].set_index("game_id")[T]; Aw = long[long.is_home == 0].set_index("game_id")[T]
m = m.merge((Hm + Aw).add_prefix("s_").reset_index(), on="game_id", how="left")
m["exp_pts"] = (m.game_id.map(Hm.f_pf) + m.game_id.map(Aw.f_pa)) / 2 + (m.game_id.map(Aw.f_pf) + m.game_id.map(Hm.f_pa)) / 2
m["total"] = m.home_score + m.away_score
# ---- rain and snow in past games, from the play-by-play weather note ----
wx = []
for f in sorted(glob.glob(f"{D}/pbp_20*.csv.gz")):
    try: wx.append(pd.read_csv(f, usecols=["game_id", "weather"], low_memory=False).drop_duplicates("game_id"))
    except Exception as x: print("weather notes skipped for", f, repr(x))
wx = pd.concat(wx); w = wx.weather.fillna("").str.lower()
wx["precip"] = w.str.contains("rain|snow|shower|drizzle|sleet|flurr|storm|wintry").astype(float); wx.loc[w.str.contains("indoor|n/a"), "precip"] = 0
m = m.merge(wx[["game_id", "precip"]], on="game_id", how="left"); m["precip"] = np.where(m.indoor == 1, 0, m.precip.fillna(0))
# ---- forecast for the games still to be played ----
m["fc"] = ""
if os.path.exists(f"{OUT}/forecast.csv"):
    fc = pd.read_csv(f"{OUT}/forecast.csv").set_index("game_id")
    for gid, r in fc.iterrows():
        k = (m.game_id == gid) & ~m.played & (m.indoor == 0)
        if not k.any(): continue
        if pd.notna(r.precip_chance): m.loc[k, "precip"] = float(r.precip_chance) / 100; m.loc[k, "fc"] = "yes"
        if pd.notna(r.temp_f): m.loc[k, "temp_f"] = float(r.temp_f)
        if pd.notna(r.wind_mph): m.loc[k, "wind_f"] = float(r.wind_mph)
    m["cold"] = (m.temp_f < 35).astype(int); m["windy"] = (m.wind_f >= 15).astype(int)
F = ["s_" + c for c in T] + ["exp_pts", "indoor", "temp_f", "wind_f", "cold", "windy", "div_game", "is_post", "precip"]
F = [c for c in F if c in m.columns]
done = m[m.played & m.total_line.notna() & m.total.notna()]
m[F] = m[F].fillna(done[F].median()); done = m.loc[done.index]
def fit(tr):
    sc = StandardScaler().fit(tr[F]); r = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(sc.transform(tr[F]), tr.total); return sc, r
# ---- honest test: each season predicted from earlier seasons only ----
ps = []
for S in sorted(done.season.unique()):
    tr, te = done[done.season < S], done[done.season == S]
    if S < 2020 or len(tr) < 500 or te.empty: continue
    sc, r = fit(tr); ps.append(te.assign(pt=r.predict(sc.transform(te[F]))))
rep = {}
if ps:
    a = pd.concat(ps); wet = a[a.precip > 0]; b = wet[wet.total != wet.total_line]
    rep = dict(games=int(len(a)), model_miss=round(float(np.abs(a.total - a.pt).mean()), 2), line_miss=round(float(np.abs(a.total - a.total_line).mean()), 2),
               wet_games=int(len(wet)), wet_model_miss=round(float(np.abs(wet.total - wet.pt).mean()), 2), wet_line_miss=round(float(np.abs(wet.total - wet.total_line).mean()), 2),
               wet_under_rate=round(float((b.total < b.total_line).mean()), 3))
sc, r = fit(done)
rep["rain_effect_points"] = round(float(r.coef_[F.index("precip")] / sc.scale_[F.index("precip")]), 2)
print("totals test:", json.dumps(rep)); json.dump(rep, open(f"{OUT}/totals_report.json", "w"), indent=1)
up = m[~m.played].copy()
if os.path.exists(f"{OUT}/predictions_next_week.csv"): up = up[up.game_id.isin(pd.read_csv(f"{OUT}/predictions_next_week.csv").game_id)]
if len(up):
    up["pred_total"] = np.round(r.predict(sc.transform(up[F])), 1)
    up["rain_points"] = np.round(up.precip * rep["rain_effect_points"], 1)
    t = up[["game_id", "away_team", "home_team", "pred_total", "total_line", "precip", "rain_points", "temp_f", "wind_f", "fc"]].rename(columns={"precip": "precip_used", "fc": "forecast_used"})
    t.to_csv(f"{OUT}/totals.csv", index=False); print(t.to_string(index=False))
else:
    pd.DataFrame(columns=["game_id", "pred_total", "total_line"]).to_csv(f"{OUT}/totals.csv", index=False); print("no upcoming games")
