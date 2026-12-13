"""The model's running record: every logged pick against the result and against the betting line.
Usage: python scripts/record.py <data_dir> <out_dir>"""
import sys, json, datetime, numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
log = pd.read_csv(f"{OUT}/picks_log.csv", dtype={"espn": str})
g = pd.read_csv(f"{D}/games.csv")[["game_id", "home_score", "away_score"]]
r = log.merge(g, on="game_id", how="left"); r = r[r.home_score.notna()].copy()
r["margin_home"] = r.home_score - r.away_score
r["winner"] = np.where(r.margin_home > 0, r.home, np.where(r.margin_home < 0, r.away, "TIE"))
r = r[r.winner != "TIE"]
r["model_hit"] = r.pick == r.winner
r["line_pick"] = np.where(r.spread_home > 0, r.home, np.where(r.spread_home < 0, r.away, ""))
r["line_hit"] = np.where(r.line_pick == "", np.nan, r.line_pick == r.winner)
r["miss_pts"] = (r.margin_home - r.pred_margin_home).abs().round(1)
if "flag_key_player" not in r: r["flag_key_player"] = False
for c in ("flag_vs_line", "flag_new_qb", "flag_wet", "flag_key_player"): r[c] = r[c].astype(str).str.lower() == "true"
def tally(x):
    lh = x.line_hit.dropna()
    return dict(games=int(len(x)), model_wins=int(x.model_hit.sum()), model_losses=int((~x.model_hit).sum()),
                model_pct=round(float(x.model_hit.mean()), 3) if len(x) else None,
                line_wins=int(lh.sum()), line_losses=int(len(lh) - lh.sum()), line_pct=round(float(lh.mean()), 3) if len(lh) else None,
                avg_miss_pts=round(float(x.miss_pts.mean()), 1) if len(x) else None)
rec = dict(updated=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), tracking_since="2026 week 13",
           overall=tally(r), caution_flag=tally(r[r.flag_vs_line]), new_qb_note=tally(r[r.flag_new_qb]), wet_note=tally(r[r.flag_wet]), key_player_note=tally(r[r.flag_key_player]),
           no_flags=tally(r[~(r.flag_vs_line | r.flag_new_qb | r.flag_wet | r.flag_key_player)]),
           by_week=[dict(season=int(s), week=int(w), **tally(x)) for (s, w), x in r.groupby(["season", "week"])])
json.dump(rec, open(f"{OUT}/record.json", "w"), indent=1)
r[["season", "week", "gameday", "away", "home", "pick", "win_prob", "winner", "model_hit", "line_pick", "line_hit", "pred_margin_home", "margin_home", "miss_pts",
   "flag_vs_line", "flag_new_qb", "flag_wet", "flag_key_player", "espn"]].to_csv(f"{OUT}/record.csv", index=False)
o = rec["overall"]; f = lambda t: f"{t['model_wins']}-{t['model_losses']}" if t["games"] else "0-0"
L = ["# Model record", "", f"Updated {rec['updated']}. Tracking began with 2026 week 13. Picks are the last ones made before kickoff.", "",
     f"**Model: {f(o)}" + (f" ({o['model_pct']:.0%})" if o["games"] else "") + f"** | Betting line: {o['line_wins']}-{o['line_losses']}" + (f" ({o['line_pct']:.0%})" if o["line_pct"] is not None else ""), "",
     "| Situation | Model record |", "|---|---|", f"| No flags | {f(rec['no_flags'])} |", f"| Caution: disagreed with line | {f(rec['caution_flag'])} |",
     f"| Note: new QB | {f(rec['new_qb_note'])} |", f"| Note: wet weather | {f(rec['wet_note'])} |",
     f"| Note: key player in doubt | {f(rec['key_player_note'])} |", "",
     "| Week | Model | Line |", "|---|---|---|"] + [f"| {w['season']} wk {w['week']} | {w['model_wins']}-{w['model_losses']} | {w['line_wins']}-{w['line_losses']} |" for w in rec["by_week"]]
L += ["", "A small sample says little. Over 1,874 tested games the model picked about 66% of winners and the betting line about 67%."]
open(f"{OUT}/record.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
