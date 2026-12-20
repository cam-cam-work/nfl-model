"""Kickoff forecast for each upcoming outdoor game, from the National Weather Service.
Usage: python scripts/weather.py <out_dir>      -> <out_dir>/forecast.csv
Columns: game_id, precip_chance (%), forecast (short text), temp_f, wind_mph. Never fatal: a game without a forecast is left blank."""
import sys, re, requests, pandas as pd
OUT = sys.argv[1]
STADIUM = {"ARI": (33.5276, -112.2626), "ATL": (33.7554, -84.4008), "BAL": (39.2780, -76.6227), "BUF": (42.7738, -78.7870), "CAR": (35.2258, -80.8528),
           "CHI": (41.8623, -87.6167), "CIN": (39.0955, -84.5161), "CLE": (41.5061, -81.6995), "DAL": (32.7473, -97.0945), "DEN": (39.7439, -105.0201),
           "DET": (42.3400, -83.0456), "GB": (44.5013, -88.0622), "HOU": (29.6847, -95.4107), "IND": (39.7601, -86.1639), "JAX": (30.3239, -81.6373),
           "KC": (39.0489, -94.4839), "LA": (33.9535, -118.3392), "LAC": (33.9535, -118.3392), "LV": (36.0909, -115.1833), "MIA": (25.9580, -80.2389),
           "MIN": (44.9736, -93.2575), "NE": (42.0909, -71.2643), "NO": (29.9511, -90.0812), "NYG": (40.8135, -74.0745), "NYJ": (40.8135, -74.0745),
           "PHI": (39.9008, -75.1675), "PIT": (40.4468, -80.0158), "SEA": (47.5952, -122.3316), "SF": (37.4033, -121.9694), "TB": (27.9759, -82.5033),
           "TEN": (36.1665, -86.7713), "WAS": (38.9076, -76.8645)}
H = {"User-Agent": "nfl-model weekly picks (github actions)"}
def mph(text):
    """'10 mph' -> 10.0, '5 to 15 mph' -> 10.0 (middle of the range), anything else -> None."""
    n = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(text or ""))]
    return sum(n) / len(n) if n else None
def forecast(team, kickoff_utc):
    try:
        lat, lon = STADIUM[team]
        url = requests.get(f"https://api.weather.gov/points/{lat},{lon}", headers=H, timeout=30).json()["properties"]["forecastHourly"]
        for per in requests.get(url, headers=H, timeout=30).json()["properties"]["periods"]:
            a = pd.Timestamp(per["startTime"]).tz_convert("UTC"); b = pd.Timestamp(per["endTime"]).tz_convert("UTC")
            if a <= kickoff_utc < b:
                t = per.get("temperature")
                if t is not None and per.get("temperatureUnit") == "C": t = t * 9 / 5 + 32
                return dict(precip_chance=(per.get("probabilityOfPrecipitation") or {}).get("value") or 0, forecast=per.get("shortForecast"),
                            temp_f=t, wind_mph=mph(per.get("windSpeed")))
    except Exception as x:
        print("forecast skipped for", team, repr(x))
    return {}
if __name__ == "__main__":
    p = pd.read_csv(f"{OUT}/predictions_next_week.csv"); rows = []
    for r in p.itertuples():
        f = {}
        if r.roof in ("outdoors", "open") and r.location != "Neutral":
            f = forecast(r.home_team, pd.Timestamp(f"{r.gameday} {r.gametime}", tz="America/New_York").tz_convert("UTC"))
        rows.append(dict(game_id=r.game_id, precip_chance=f.get("precip_chance"), forecast=f.get("forecast"), temp_f=f.get("temp_f"), wind_mph=f.get("wind_mph")))
    d = pd.DataFrame(rows, columns=["game_id", "precip_chance", "forecast", "temp_f", "wind_mph"]); d.to_csv(f"{OUT}/forecast.csv", index=False)
    print(d.to_string(index=False))
