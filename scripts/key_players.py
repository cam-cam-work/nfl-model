"""List each team's key players and their injury status for the coming week.
Key = carries 20%+ of the team's rushing and receiving yards over its last six games, or is its main passer.
Never fatal. Usage: python scripts/key_players.py <data_dir> <out_dir>"""
import sys, os, datetime, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
path = f"{OUT}/key_players.csv"
try:
    if os.path.exists(path): os.remove(path)
    now = datetime.datetime.now(datetime.timezone.utc); season = now.year if now.month >= 8 else now.year - 1
    g = pd.read_csv(f"{D}/games.csv"); todo = g[(g.season == season) & g.home_score.isna()]
    if todo.empty: raise SystemExit("no unplayed games")
    week = int(todo.week.min()); wk = todo[todo.week == week]
    teams = sorted(set(wk.home_team.replace(FIX)) | set(wk.away_team.replace(FIX)))
    pl = pd.read_csv(f"{D}/pl_{season}.csv", low_memory=False); pl["team"] = pl.team.replace(FIX)
    pl["scr"] = pl.rushing_yards.fillna(0) + pl.receiving_yards.fillna(0); pl["attempts"] = pl.attempts.fillna(0)
    status = {}
    try:
        inj = pd.read_csv(f"{D}/inj_{season}.csv"); inj = inj[(inj.week == week) & inj.report_status.notna()]
        status.update(dict(zip(inj.gsis_id, inj.report_status)))
    except Exception as x: print("no injury file:", repr(x))
    if os.path.exists(f"{D}/espn_status_now.csv"):                      # fresher on game weekends
        es = pd.read_csv(f"{D}/espn_status_now.csv"); status.update(dict(zip(es.gsis_id, es.status)))
    rows = []
    for t in teams:
        x = pl[(pl.team == t) & (pl.week < week)]; prev = sorted(x.week.unique())[-6:]
        y = x[x.week.isin(prev)]
        if len(prev) < 3 or y.scr.sum() <= 0: continue
        agg = y.groupby(["player_id", "player_display_name", "position"]).agg(scr=("scr", "sum"), att=("attempts", "sum")).reset_index()
        agg["share"] = agg.scr / y.scr.sum()
        qb = agg.sort_values("att", ascending=False).head(1); qb = qb[qb.att >= 60]
        keys = pd.concat([agg[agg.share >= 0.20], qb]).drop_duplicates("player_id")
        for k in keys.itertuples():
            rows.append(dict(team=t, gsis_id=k.player_id, name=k.player_display_name, pos=k.position, yard_share=round(k.share, 3),
                             status=status.get(k.player_id, "")))
    d = pd.DataFrame(rows); d.to_csv(path, index=False)
    f = d[d.status.isin(["Questionable", "Doubtful", "Out"])]
    print(f"week {week}: {len(d)} key players on {d.team.nunique()} teams; {len(f)} in doubt:", "; ".join(f.name + " " + f.team + " " + f.status) or "none")
except SystemExit as x:
    print("key_players:", x)
except Exception as x:
    print("key_players skipped:", repr(x))
