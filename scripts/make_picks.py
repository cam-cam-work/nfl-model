"""Turn the model's output into the weekly picks with caution flags. Training is untouched.
Usage: python scripts/make_picks.py <out_dir>
Flags:  vs_line = model picks a different winner than the betting line (the only flag with a proven record: ~48% right)
        new_qb  = either team's starter differs from its last game      (note only: picks were as reliable as usual)
        wet     = 50%+ chance of rain or snow at kickoff, outdoors      (note only)
Forecasts come from scripts/weather.py and total points from scripts/totals.py; both are optional.
        key_player = a player carrying 20%+ of his team's rushing and receiving yards, or its usual quarterback,
                     is questionable, doubtful or out                    (note only: 68% right in 327 tested games)"""
import sys, os, datetime, numpy as np, pandas as pd
OUT = sys.argv[1]
def table(name, cols):
    """An optional file written by an earlier step, keyed by game; empty when that step did not run."""
    try: return pd.read_csv(f"{OUT}/{name}").drop_duplicates("game_id").set_index("game_id")
    except Exception: return pd.DataFrame(columns=cols)
FC = table("forecast.csv", ["precip_chance", "forecast", "temp_f", "wind_mph"])      # scripts/weather.py
TOT = table("totals.csv", ["pred_total", "total_line"])                              # scripts/totals.py
def val(t, gid, col):
    v = t.at[gid, col] if (gid in t.index and col in t.columns) else None
    return None if pd.isna(v) else v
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
    pop, txt = val(FC, r.game_id, "precip_chance"), val(FC, r.game_id, "forecast")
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
                     away_qb=r.away_qb_name, home_qb=r.home_qb_name, line_source=r.line_source,
                     temp_f=val(FC, r.game_id, "temp_f"), wind_mph=val(FC, r.game_id, "wind_mph"),
                     pred_total=val(TOT, r.game_id, "pred_total"), total_line=val(TOT, r.game_id, "total_line")))
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/picks.csv", index=False)
stamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
L = [f"# Week {int(d.week.iloc[0])} picks", "", f"Updated {stamp}. Model version 5 (12 inputs). Not betting advice.", "",
     "| Game | Pick | Margin | Line | Total points | Flags |", "|---|---|---|---|---|---|"]
for r in d.itertuples():
    line = "n/a" if pd.isna(r.spread_home) else ("pick'em" if r.spread_home == 0 else f"{r.home if r.spread_home > 0 else r.away} by {abs(r.spread_home):g}")
    f = (["CAUTION: disagrees with line"] if r.flag_vs_line else []) + (["new QB"] if r.flag_new_qb else []) + (["wet weather"] if r.flag_wet else []) + ([f"key player in doubt: {r.key_player_note}"] if r.flag_key_player else [])
    tot = "n/a" if pd.isna(r.pred_total) else (f"{r.pred_total:.1f}" + ("" if pd.isna(r.total_line) else f" (line {r.total_line:g})"))
    L.append(f"| {r.away} at {r.home} | {r.pick} {r.win_prob:.0%} | {r.margin} | {line} | {tot} | {', '.join(f) or '-'} |")
L += ["", "Total points is a separate estimate that includes the rain and snow forecast. In testing the over/under line was slightly more accurate than this estimate overall."]
# running log: the latest pick made before each game kicked off (only unplayed games are ever in `d`)
d2 = d.assign(logged=stamp)
if os.path.exists(f"{OUT}/picks_log.csv"):
    old = pd.read_csv(f"{OUT}/picks_log.csv", dtype={"espn": str})
    d2 = pd.concat([old[~old.game_id.isin(d2.game_id)], d2.astype({"espn": str})], ignore_index=True)
d2.sort_values(["season", "week", "gameday", "gametime"]).to_csv(f"{OUT}/picks_log.csv", index=False)
open(f"{OUT}/picks.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
