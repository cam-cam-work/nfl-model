"""Current NFL lines from The Odds API (free tier: 500 credits a month; this call costs 2).
Needs the repository secret ODDS_API_KEY; without it the step does nothing. Never fatal.
Usage: python scripts/odds_api.py <out_dir> <log_csv>"""
import os, sys, datetime, statistics, requests, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from teams import NAMES
OUT, LOG = sys.argv[1], sys.argv[2]
KEY = os.environ.get("ODDS_API_KEY", "").strip()
try:
    if os.path.exists(f"{OUT}/lines_now.csv"): os.remove(f"{OUT}/lines_now.csv")     # never reuse a stale snapshot
    if not KEY: raise SystemExit("no ODDS_API_KEY secret set; skipping")
    r = requests.get("https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds",
                     params=dict(apiKey=KEY, regions="us", markets="spreads,h2h", oddsFormat="american"), timeout=40)
    print("odds api status", r.status_code, "| credits left this month:", r.headers.get("x-requests-remaining"))
    r.raise_for_status()
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"); rows = []
    for ev in r.json():
        h, a = NAMES.get(ev.get("home_team")), NAMES.get(ev.get("away_team"))
        if not h or not a: continue
        sp, ml = [], []
        for b in ev.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    if o.get("name") != ev.get("home_team"): continue
                    if m.get("key") == "spreads" and o.get("point") is not None: sp.append(float(o["point"]))
                    if m.get("key") == "h2h" and o.get("price") is not None: ml.append(float(o["price"]))
        if not sp: continue
        rows.append(dict(snapshot=now, commence=ev.get("commence_time"), away=a, home=h, books=len(sp),
                         spread_home=-statistics.median(sp),                # + = home favoured, same convention as the picks
                         home_moneyline=statistics.median(ml) if ml else None))
    d = pd.DataFrame(rows)
    if d.empty: raise SystemExit("no lines returned")
    d.to_csv(f"{OUT}/lines_now.csv", index=False)
    os.makedirs(os.path.dirname(LOG) or ".", exist_ok=True)
    d.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)   # running history, so movement builds up over time
    print(f"saved lines for {len(d)} games from a median of {int(d.books.median())} sportsbooks")
except SystemExit as x:
    print("odds_api:", x)
except Exception as x:
    print("odds_api skipped:", repr(x))
