"""One-time/occasional pull of ESPN's opening and closing betting lines for past NFL games.
Usage: python scripts/espn_odds.py <data_dir> <odds_csv> [max_games]   (resumes where it left off)"""
import sys, os, time, requests, pandas as pd
D, PATH = sys.argv[1], sys.argv[2]; MAXN = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
g = pd.read_csv(f"{D}/games.csv"); g = g[(g.season >= 2017) & g.espn.notna() & g.home_score.notna()]
done = set(pd.read_csv(PATH, dtype=str).espn) if os.path.exists(PATH) else set()
def num(x):
    try: return float(str(x).replace("+", "").replace("EVEN", "100").replace("PK", "0"))
    except Exception: return None
def side(o, key, field):
    return num((((o or {}).get(key) or {}).get(field) or {}).get("american"))
rows, n = [], 0
for r in g.sort_values("gameday", ascending=False).itertuples():
    eid = str(int(r.espn))
    if eid in done: continue
    if n >= MAXN: break
    n += 1
    try:
        j = requests.get(f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{eid}/competitions/{eid}/odds", timeout=30).json()
        items = j.get("items", [])
        if not items: rows.append(dict(espn=eid, game_id=r.game_id, provider="none"))
        for it in items:
            h = it.get("homeTeamOdds") or {}
            rows.append(dict(espn=eid, game_id=r.game_id, provider=(it.get("provider") or {}).get("name"), details=it.get("details"),
                             spread=it.get("spread"), over_under=it.get("overUnder"), home_ml=h.get("moneyLine"), home_favorite=h.get("favorite"),
                             home_spread_open=side(h, "open", "pointSpread"), home_spread_close=side(h, "close", "pointSpread"),
                             home_spread_current=side(h, "current", "pointSpread"),
                             home_ml_open=side(h, "open", "moneyLine"), home_ml_close=side(h, "close", "moneyLine"),
                             total_open=side(it, "open", "total"), total_close=side(it, "close", "total"),
                             has_history=bool(it.get("spreadHistory"))))
    except Exception as x:
        print("failed", eid, repr(x))
    time.sleep(0.12)
    if n % 200 == 0: print(n, "games fetched", flush=True)
if rows:
    new = pd.DataFrame(rows)
    if os.path.exists(PATH): new = pd.concat([pd.read_csv(PATH, dtype=str), new.astype(str)], ignore_index=True)
    new.to_csv(PATH, index=False)
print("fetched", n, "games this run; file now has", len(pd.read_csv(PATH, dtype=str).espn.unique()) if os.path.exists(PATH) else 0, "games")
