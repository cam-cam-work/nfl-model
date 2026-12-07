# nfl-model

Weekly NFL game picks from a 12-input model (version 5), with caution flags.

- `out/picks.md` and `out/picks.csv`: the current week's picks, refreshed automatically.
- `out/report.json`: how each model version has tested.
- `odds/espn_odds.csv`: ESPN opening and closing betting lines for past games (for research).
- `scripts/`: data download, feature building, the model, and the flag rules.

Data comes from the public nflverse project, ESPN's public feeds and the National Weather Service.
The picks are a statistical estimate, not betting advice. In testing the model picked about 66% of
winners, slightly below the betting line.
