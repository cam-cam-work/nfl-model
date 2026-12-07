"""Overlay ESPN's current list of players ruled out onto this week's injury report, because the
official feed and the nflverse file lag on game weekends. Never fatal: on any problem the nflverse
statuses are left as they are. Usage: python scripts/espn_injuries.py <data_dir>"""
import sys, datetime, requests, pandas as pd
D = sys.argv[1]
ESPN2NFL = {"WSH": "WAS", "LAR": "LA"}
try:
    g = pd.read_csv(f"{D}/games.csv")
    now = datetime.datetime.utcnow(); season = now.year if now.month >= 8 else now.year - 1
    todo = g[(g.season == season) & g.home_score.isna()]
    if todo.empty: raise SystemExit("no unplayed games")
    week = int(todo.week.min()); wk = todo[todo.week == week]
    teams = set(wk.home_team) | set(wk.away_team)
    j = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries", timeout=60).json()
    rows = []
    for t in j.get("injuries", []):
        for it in t.get("injuries", []):
            a = it.get("athlete", {}); st = (it.get("status") or "").strip()
            ab = (a.get("team") or {}).get("abbreviation") or ""
            rows.append(dict(espn_id=str(a.get("id") or it.get("id") or ""), name=a.get("displayName"), status=st,
                             pos=(a.get("position") or {}).get("abbreviation"), team=ESPN2NFL.get(ab, ab)))
    e = pd.DataFrame(rows)
    if len(e) < 40: raise SystemExit(f"ESPN list too short ({len(e)}); leaving injuries unchanged")
    e = e[e.status.isin(["Out", "Doubtful"]) & e.team.isin(teams)]
    pm = pd.read_csv(f"{D}/players_master.csv", usecols=["gsis_id", "espn_id"], dtype=str, low_memory=False)
    pm["espn_id"] = pm.espn_id.str.replace(r"\.0$", "", regex=True)
    e = e.merge(pm.dropna().drop_duplicates("espn_id"), on="espn_id", how="left").dropna(subset=["gsis_id"])
    path = f"{D}/inj_{season}.csv"
    try: inj = pd.read_csv(path)
    except FileNotFoundError: inj = pd.DataFrame(columns=["season", "game_type", "team", "week", "gsis_id", "position", "full_name", "report_status"])
    w = inj[inj.week == week].copy(); rest = inj[inj.week != week]
    live = w.team.isin(teams)
    w.loc[live & w.report_status.isin(["Out", "Doubtful"]) & ~w.gsis_id.isin(e.gsis_id), "report_status"] = "Questionable"
    w.loc[w.gsis_id.isin(e.gsis_id), "report_status"] = "Out"
    add = e[~e.gsis_id.isin(w.gsis_id)]
    new = pd.DataFrame({"season": season, "game_type": "REG", "team": add.team, "week": week, "gsis_id": add.gsis_id,
                        "position": add.pos, "full_name": add.name, "report_status": "Out"})
    pd.concat([rest, w, new], ignore_index=True).to_csv(path, index=False)
    print(f"week {week}: {len(e)} players ruled out across {e.team.nunique()} teams (ESPN)")
except SystemExit as x:
    print("espn_injuries:", x)
except Exception as x:
    print("espn_injuries skipped:", repr(x))
