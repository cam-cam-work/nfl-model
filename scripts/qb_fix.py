"""When a team's listed starting quarterback has been ruled out, switch this week's game to his backup.
Usage: python scripts/qb_fix.py <data_dir>      (edits <data_dir>/games.csv, which fetch.py downloads fresh on every run)
The schedule file can keep naming the usual starter for days after he is ruled out, which makes the model rate his team too highly.
"Ruled out" = Out or Doubtful on this week's injury report (ESPN's list when available, otherwise the league report).
Backup = the team's quarterback with the most pass attempts this season who is not ruled out himself; if none has thrown a pass,
         a quarterback on the team's current roster list. Never fatal: with no clear backup the game is left as it was."""
import sys, os, glob, pandas as pd
D = sys.argv[1]
ALIAS = {"LAR": "LA", "OAK": "LV", "SD": "LAC", "STL": "LA", "JAC": "JAX", "WSH": "WAS"}
try:
    g = pd.read_csv(f"{D}/games.csv", low_memory=False)
    todo = g[g.home_score.isna() & g.away_score.isna()]
    if todo.empty: raise SystemExit("no games left to play")
    season = int(todo.season.min()); week = int(todo[todo.season == season].week.min())
    now = todo[(todo.season == season) & (todo.week == week)]
    out = set()
    if os.path.exists(f"{D}/espn_status_now.csv"):
        e = pd.read_csv(f"{D}/espn_status_now.csv"); out |= set(e[e.status.isin(["Out", "Doubtful"])].gsis_id.dropna())
    if os.path.exists(f"{D}/inj_{season}.csv"):
        i = pd.read_csv(f"{D}/inj_{season}.csv", low_memory=False); out |= set(i[(i.week == week) & i.report_status.isin(["Out", "Doubtful"])].gsis_id.dropna())
    use = ["player_id", "player_display_name", "position", "season", "week", "team", "attempts"]
    pl = pd.concat([pd.read_csv(f, usecols=use, low_memory=False) for f in sorted(glob.glob(f"{D}/pl_20*.csv"))[-3:]])
    pl = pl[(pl.position == "QB") & (pl.attempts.fillna(0) > 0)].assign(team=lambda d: d.team.replace(ALIAS))
    career = pl.groupby("player_id").attempts.sum()
    def backup(team):
        s = pl[(pl.season == season) & (pl.team == team) & ~pl.player_id.isin(out)]
        if len(s):
            best = s.groupby(["player_id", "player_display_name"]).attempts.sum().sort_values(ascending=False).index[0]
            return best[0], best[1], "most attempts this season"
        try:                                            # nobody else has thrown a pass: fall back to the roster list
            m = pd.read_csv(f"{D}/players_master.csv", low_memory=False)
            m = m[(m.position == "QB") & (m.latest_team.replace(ALIAS) == team) & (m.last_season == season) & ~m.gsis_id.isin(out) & m.gsis_id.notna()]
            if "status" in m.columns and (m.status == "ACT").any(): m = m[m.status == "ACT"]
            if len(m):
                m = m.assign(att=m.gsis_id.map(career).fillna(0)).sort_values(["att", "years_of_experience"], ascending=False)
                return m.gsis_id.iloc[0], m.display_name.iloc[0], "roster list"
        except Exception as x: print("roster fallback skipped:", repr(x))
        return None
    n = 0
    for idx, r in now.iterrows():
        for side in ("home", "away"):
            qid, team = r[f"{side}_qb_id"], r[f"{side}_team"]
            if pd.isna(qid) or qid not in out: continue
            b = backup(team)
            if b is None: print(f"{team}: {r[f'{side}_qb_name']} is ruled out but no backup could be identified; left unchanged"); continue
            print(f"{team}: {r[f'{side}_qb_name']} is ruled out -> using {b[1]} ({b[2]}) for {r.game_id}")
            g.loc[idx, f"{side}_qb_id"] = b[0]; g.loc[idx, f"{side}_qb_name"] = b[1]; n += 1
    if n: g.to_csv(f"{D}/games.csv", index=False)
    print(f"week {week}: {n} starting quarterback(s) replaced")
except SystemExit as x:
    print("qb_fix:", x)
except Exception as x:
    print("qb_fix skipped:", repr(x))
