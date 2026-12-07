"""Starter and player-level features, using only games before each kickoff.
Usage: python3 -I players.py <data_dir>   -> writes <data_dir>/players.csv
"""
import sys, glob, numpy as np, pandas as pd, warnings
from collections import defaultdict
warnings.filterwarnings("ignore")
D = sys.argv[1]
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
g = pd.read_csv(f"{D}/games.csv"); g = g[g.season >= 2011].copy()
for c in ("home_team", "away_team"): g[c] = g[c].replace(FIX)
g["played"] = g.home_score.notna()
use = ["player_id", "player_display_name", "position", "season", "week", "game_id", "team", "completions", "attempts", "passing_yards",
       "passing_tds", "passing_interceptions", "sacks_suffered", "passing_epa", "carries", "rushing_yards", "targets", "receiving_yards",
       "def_tackles_solo", "def_tackle_assists", "def_sacks", "def_interceptions", "def_pass_defended"]
P = pd.concat([pd.read_csv(f, usecols=use, low_memory=False) for f in sorted(glob.glob(f"{D}/pl_*.csv"))])
P["team"] = P.team.replace(FIX)
num = [c for c in use if c not in ("player_id", "player_display_name", "position", "game_id", "team")]
P[num] = P[num].fillna(0)
P = P.merge(g[["game_id", "gameday"]], on="game_id").sort_values(["player_id", "gameday"])
P["scrim"] = P.rushing_yards + P.receiving_yards
P["defprod"] = P.def_tackles_solo + 0.5 * P.def_tackle_assists + 2 * P.def_sacks + 2 * P.def_interceptions + P.def_pass_defended
for c in ("rushing_yards", "receiving_yards", "scrim", "defprod", "carries", "targets"):
    P["ew_" + c] = P.groupby("player_id")[c].transform(lambda x: x.ewm(halflife=4).mean())   # includes that game; only read by later games

# roster snapshot per (team, game): player -> latest rolling values
snap = defaultdict(dict)
for r in P.itertuples():
    snap[(r.team, r.game_id)][r.player_id] = (r.position, r.ew_rushing_yards, r.ew_receiving_yards, r.ew_scrim, r.ew_defprod, r.ew_carries)

# quarterback game logs
qb = defaultdict(list)
for r in P[P.attempts >= 5].sort_values("gameday").itertuples():
    qb[r.player_id].append((r.gameday, r.completions, r.attempts, r.passing_yards, r.passing_tds, r.passing_interceptions, r.sacks_suffered, r.passing_epa, r.rushing_yards))
PRIOR_ATT, R = 150, dict(cmp=0.60, ypa=6.2, td=0.033, intr=0.028, sack=0.075, epa=-0.05)   # replacement-level passer
def qb_feats(pid, day):
    rows = [x for x in qb.get(pid, []) if x[0] < day][-16:]
    a = np.array([x[1:] for x in rows], dtype=float) if rows else np.zeros((0, 8))
    cmp_, att, yds, td, it, sk, epa, ry = a.sum(axis=0) if len(a) else [0] * 8
    db = att + sk; n = len(a)
    return dict(qb_cmp_pct=(cmp_ + R["cmp"] * PRIOR_ATT) / (att + PRIOR_ATT), qb_ypa=(yds + R["ypa"] * PRIOR_ATT) / (att + PRIOR_ATT),
                qb_td_rate=(td + R["td"] * PRIOR_ATT) / (att + PRIOR_ATT), qb_int_rate=(it + R["intr"] * PRIOR_ATT) / (att + PRIOR_ATT),
                qb_sack_rate=(sk + R["sack"] * PRIOR_ATT) / (db + PRIOR_ATT), qb_epa_db=(epa + R["epa"] * PRIOR_ATT) / (db + PRIOR_ATT),
                qb_pass_ypg=(yds + 190 * 4) / (n + 4), qb_rush_ypg=(ry + 10 * 4) / (n + 4), qb_games=n)

inj = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/inj_*.csv"))]); inj["team"] = inj.team.replace(FIX)
inj = inj[inj.report_status.isin(["Out", "Doubtful"])]
out = defaultdict(set)
for r in inj.itertuples(): out[(r.season, r.week, r.team)].add(r.gsis_id)

sched = defaultdict(list)
gs = g.sort_values(["gameday", "gametime", "game_id"])
rows = []
for r in gs.itertuples():
    for team, qid in ((r.home_team, r.home_qb_id), (r.away_team, r.away_qb_id)):
        prev = sched[team][-3:]
        roster = {}
        for gid in prev: roster.update(snap.get((team, gid), {}))     # later games overwrite earlier ones
        o = out.get((r.season, r.week, team), set())
        avail = {k: v for k, v in roster.items() if k not in o}
        gone = [v for k, v in roster.items() if k in o]
        rec = sorted((v[2] for v in avail.values()), reverse=True)
        rush = max(avail.values(), key=lambda v: v[1], default=None)
        f = dict(game_id=r.game_id, team=team,
                 top_rush_ypg=rush[1] if rush else np.nan,
                 top_rec_ypg=rec[0] if rec else np.nan, top3_rec_ypg=sum(rec[:3]) if rec else np.nan,
                 out_skill_yards=sum(v[3] for v in gone if v[0] in ("RB", "WR", "TE", "FB")),
                 out_def_prod=sum(v[4] for v in gone))
        f.update(qb_feats(qid, r.gameday) if isinstance(qid, str) else {k: np.nan for k in qb_feats("x", "0")})
        rows.append(f)
        if r.played: sched[team].append(r.game_id)
F = pd.DataFrame(rows); F.to_csv(f"{D}/players.csv", index=False)
print(F.shape, F.isna().mean().round(3).to_dict())
print(F[F.game_id == "2026_13_KC_LA"].round(3).T.to_string())
print(F[F.game_id.str.startswith("2026")].sort_values("qb_epa_db").drop_duplicates("team", keep="last")[["team", "qb_cmp_pct", "qb_ypa", "qb_epa_db"]].round(3).tail(5).to_string(index=False))
