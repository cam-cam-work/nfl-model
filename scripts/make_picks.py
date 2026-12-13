"""Turn the model's output into the weekly picks with caution flags. Training is untouched.
Usage: python scripts/make_picks.py <out_dir>
Flags:  vs_line = model picks a different winner than the betting line (the only flag with a proven record: ~48% right)
        new_qb  = either team's starter differs from its last game      (note only: picks were as reliable as usual)
        wet     = 50%+ chance of rain or snow at kickoff, outdoors      (note only)
        key_player = a player carrying 20%+ of his team's rushing and receiving yards, or its usual quarterback,
                     is questionable, doubtful or out                    (note only: 68% right in 327 tested games)"""
import sys, os, datetime, requests, numpy as np, pandas as pd
OUT = sys.argv[1]
STADIUM = {"ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227), "BUF": (42.7738, -78.7870), "CAR": (35.2258, -80.8528),
           "CHI": (41.8623, -87.6167), "CIN": (39.0955, -84.5161), "CLE": (41.5061, -81.6995), "DAL": (32.7473, -97.0945), "DEN": (39.7439, -105.0201),
           "DET": (42.3400, -83.0456), "GB": (44.5013, -88.0622), "HOU": (29.6847, -95.4107), "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373),
           "KC": (39.0489, -94.4839), "LA": (33.9535, -118.3392), "LAC": (33.9535, -118.3392), "LV": (36.0909, -115.1833), "MIA": (25.9580, -80.2389),
           "MIN": (44.9736, -93.2575), "NE": (42.0909, -71.2643), "NO": (29.9511, -90.0812), "NYG": (40.8135, -74.0745), "NYJ": (40.8135, -74.0745),
           "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158), "SEA": (47.5952, -122.3316), "SF": (37.4033, -121.9694), "TB": (27.9759, -82.5033),
           "TEN": (36.1665, -86.7713), "WAS": (38.9076, -76.8645)}
H = {"User-Agent": "nfl-model weekly picks (github actions)"}
def forecast(team, kickoff_utc):
    """(chance of precipitation %, short text) at kickoff from the National Weather Service, or (None, None)."""
    try:
        lat, lon = STADIUM[team]
        url = requests.get(f"https://api.weather.gov/points/{lat},{lon}", headers=H, timeout=30).json()["properties"]["forecastHourly"]
        for per in requests.get(url, headers=H, timeout=30).json()["properties"]["periods"]:
            a = pd.Timestamp(per["startTime"]).tz_convert("UTC"); b = pd.Timestamp(per["endTime"]).tz_convert("UTC")
            if a <= kickoff_utc < b:
                return (per.get("probabilityOfPrecipitation") or {}).get("value") or 0, per.get("shortForecast")
    except Exception as x:
        print("forecast skipped for", team, repr(x))
    return None, None
p = pd.read_csv(f"{OUT}/predictions_next_week.csv")
p["line_source"] = "nflverse"
if os.path.exists(f"{OUT}/lines_now.csv"):                       # fresher multi-book consensus, when the odds step ran
    ln = pd.read_csv(f"{OUT}/lines_now.csv").sort_values("commence").drop_duplicates(["away", "home"])
    p = p.merge(ln[["away", "home", "spread_home", "books"]], left_on=["away_team", "home_team"], right_on=["away", "home"], how="left")
    use = p.spread_home.notna()
    p.loc[use, "spread_line"] = p.loc[use, "spread_home"]; p.loc[use, "line_source"] = "odds-api"
    print("lines from The Odds API for", int(use.sum()), "of", len(p), "games")
KEY = {}
if os.path.exists(f"{OUT}/key_players.csv"):
    kp = pd.read_csv(f"{OUT}/key_players.csv")
    for k in kp[kp.status.isin(["Questionable", "Doubtful", "Out"])].itertuples():
        KEY.setdefault(k.team, []).append(f"{k.name} ({k.pos}, {k.status.lower()})")
rows = []
for r in p.itertuples():
    home_pick = r.home_win_prob >= 0.5
    kick = pd.Timestamp(f"{r.gameday} {r.gametime}", tz="America/New_York").tz_convert("UTC")
    pop, txt = (None, None)
    if r.roof in ("outdoors", "open") and r.location != "Neutral": pop, txt = forecast(r.home_team, kick)
    wet = bool(pop is not None and pop >= 50)
    has_line = pd.notna(r.spread_line) and r.spread_line != 0
    rows.append(dict(game_id=r.game_id, espn=("" if pd.isna(r.espn) else str(int(r.espn))), season=r.season, week=r.week, gameday=r.gameday, gametime=r.gametime,
                     away=r.away_team, home=r.home_team, pick=r.home_team if home_pick else r.away_team,
                     win_prob=round(r.home_win_prob if home_pick else 1 - r.home_win_prob, 3), margin=round(abs(r.pred_margin), 1),
                     home_win_prob=round(r.home_win_prob, 3), pred_margin_home=round(r.pred_margin, 1), spread_home=r.spread_line,
                     flag_vs_line=bool(has_line and np.sign(r.pred_margin) != np.sign(r.spread_line)),
                     flag_new_qb=bool(r.any_qb_change > 0), flag_wet=wet, precip_chance=pop, forecast=txt,
                     flag_key_player=bool(KEY.get(r.away_team) or KEY.get(r.home_team)),
                     key_player_note="; ".join(KEY.get(r.away_team, []) + KEY.get(r.home_team, [])),
                     away_qb=r.away_qb_name, home_qb=r.home_qb_name, line_source=r.line_source))
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/picks.csv", index=False)
stamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
L = [f"# Week {int(d.week.iloc[0])} picks", "", f"Updated {stamp}. Model version 5 (12 inputs). Not betting advice.", "",
     "| Game | Pick | Margin | Line | Flags |", "|---|---|---|---|---|"]
for r in d.itertuples():
    line = "n/a" if pd.isna(r.spread_home) else ("pick'em" if r.spread_home == 0 else f"{r.home if r.spread_home > 0 else r.away} by {abs(r.spread_home):g}")
    f = (["CAUTION: disagrees with line"] if r.flag_vs_line else []) + (["new QB"] if r.flag_new_qb else []) + (["wet weather"] if r.flag_wet else []) + ([f"key player in doubt: {r.key_player_note}"] if r.flag_key_player else [])
    L.append(f"| {r.away} at {r.home} | {r.pick} {r.win_prob:.0%} | {r.margin} | {line} | {', '.join(f) or '-'} |")
# running log: the latest pick made before each game kicked off (only unplayed games are ever in `d`)
d2 = d.assign(logged=stamp)
if os.path.exists(f"{OUT}/picks_log.csv"):
    old = pd.read_csv(f"{OUT}/picks_log.csv", dtype={"espn": str})
    d2 = pd.concat([old[~old.game_id.isin(d2.game_id)], d2.astype({"espn": str})], ignore_index=True)
d2.sort_values(["season", "week", "gameday", "gametime"]).to_csv(f"{OUT}/picks_log.csv", index=False)
open(f"{OUT}/picks.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
