"""Overlay ESPN's current list of players ruled out onto this week's injury report, because the
official feed and the nflverse file lag on game weekends. Never fatal: on any problem the nflverse
statuses are left as they are. Usage: python scripts/espn_injuries.py <data_dir>"""
import sys, re, datetime, requests, pandas as pd
D = sys.argv[1]
ESPN2NFL = {"WSH": "WAS", "LAR": "LA"}
NAMES = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
         "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
         "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
         "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
         "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
         "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
         "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
try:
    g = pd.read_csv(f"{D}/games.csv")
    now = datetime.datetime.utcnow(); season = now.year if now.month >= 8 else now.year - 1
    import os
    if os.path.exists(f"{D}/espn_status_now.csv"): os.remove(f"{D}/espn_status_now.csv")   # never reuse a stale list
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
            team = NAMES.get(t.get("displayName")) or ESPN2NFL.get(ab, ab)      # the team is named on the outer group
            eid = a.get("id")
            if not eid:                                                           # fall back to the id inside the player link
                for l in a.get("links") or []:
                    m = re.search(r"/id/(\d+)", l.get("href") or "")
                    if m: eid = m.group(1); break
            rows.append(dict(espn_id=str(eid or ""), name=a.get("displayName"), status=st,
                             pos=(a.get("position") or {}).get("abbreviation"), team=team))
    e = pd.DataFrame(rows)
    if len(e) < 40: raise SystemExit(f"ESPN list too short ({len(e)}); leaving injuries unchanged")
    print("ESPN rows:", len(e), "| statuses:", e.status.value_counts().head(6).to_dict(), "| teams seen:", e.team.nunique())
    e = e[e.status.isin(["Out", "Doubtful", "Questionable"]) & e.team.isin(teams)]
    n_named = int(e.status.isin(["Out", "Doubtful"]).sum())
    pm = pd.read_csv(f"{D}/players_master.csv", usecols=["gsis_id", "espn_id"], dtype=str, low_memory=False)
    pm["espn_id"] = pm.espn_id.str.replace(r"\.0$", "", regex=True)
    e = e.merge(pm.dropna().drop_duplicates("espn_id"), on="espn_id", how="left")
    # second chance: match by name against this season's injury file when the id is unknown
    try:
        nm = pd.read_csv(f"{D}/inj_{season}.csv").drop_duplicates("full_name").set_index("full_name").gsis_id
        e.loc[e.gsis_id.isna(), "gsis_id"] = e.loc[e.gsis_id.isna(), "name"].map(nm)
    except Exception: pass
    e = e.dropna(subset=["gsis_id"])
    e[["team", "gsis_id", "name", "pos", "status"]].to_csv(f"{D}/espn_status_now.csv", index=False)   # read by key_players.py
    e = e[e.status.isin(["Out", "Doubtful"])]
    print(f"ruled out on this week's teams: {n_named} named by ESPN, {len(e)} matched to player ids")
    if n_named == 0 or len(e) < 0.6 * n_named:
        raise SystemExit("could not match ESPN's list reliably; leaving injuries unchanged")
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
