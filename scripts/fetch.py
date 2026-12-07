"""Download the public nflverse files the model needs. Usage: python scripts/fetch.py <data_dir>
Past seasons are skipped when already present (the workflow caches the folder); the current season is always refreshed."""
import sys, os, datetime, requests
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
R = "https://github.com/nflverse/nflverse-data/releases/download/"
now = datetime.datetime.utcnow(); SEASON = now.year if now.month >= 8 else now.year - 1
def get(url, name, always=False, required=True):
    path = os.path.join(D, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000 and not always: return
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=300)
            if r.status_code == 404 and not required: print("not published yet:", name); return
            r.raise_for_status(); open(path, "wb").write(r.content); print("fetched", name, len(r.content)); return
        except Exception as e:
            print("retry", name, e)
    if required: raise SystemExit(f"could not fetch {name}")
get(R + "schedules/games.csv", "games.csv", always=True)
get(R + "players/players.csv", "players_master.csv", always=True)
for y in range(2016, SEASON + 1):
    cur = y == SEASON
    get(R + f"stats_team/stats_team_week_{y}.csv", f"stats_{y}.csv", always=cur, required=not cur)
    get(R + f"stats_player/stats_player_week_{y}.csv", f"pl_{y}.csv", always=cur, required=not cur)
    get(R + f"pbp/play_by_play_{y}.csv.gz", f"pbp_{y}.csv.gz", always=cur, required=not cur)
    if y >= 2017: get(R + f"injuries/injuries_{y}.csv", f"inj_{y}.csv", always=cur, required=not cur)
print("season", SEASON)
