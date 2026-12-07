import sys, glob, pandas as pd, numpy as np
D=sys.argv[1]; out=[]
for f in sorted(glob.glob(f"{D}/pbp_*.csv.gz")):
    p=pd.read_csv(f,usecols=["game_id","home_team","away_team","qtr","total_home_score","total_away_score"],low_memory=False)
    p=p.dropna(subset=["qtr"]); p["qtr"]=p.qtr.clip(upper=5).astype(int)
    e=p.groupby(["game_id","home_team","away_team","qtr"])[["total_home_score","total_away_score"]].max().reset_index()
    out.append(e)
e=pd.concat(out).sort_values(["game_id","qtr"])
e[["h","a"]]=e.groupby("game_id")[["total_home_score","total_away_score"]].diff().fillna(e[["total_home_score","total_away_score"]].rename(columns={"total_home_score":"h","total_away_score":"a"}).values.tolist() and 0)
first=e.groupby("game_id").cumcount()==0
e.loc[first,"h"]=e.loc[first,"total_home_score"]; e.loc[first,"a"]=e.loc[first,"total_away_score"]
w=e.pivot_table(index=["game_id","home_team","away_team"],columns="qtr",values=["h","a"],fill_value=0)
w.columns=[f"{s}_q{q}" for s,q in w.columns]; w=w.reset_index()
for q in (1,2,3,4,5):
    for s in "ha":
        if f"{s}_q{q}" not in w: w[f"{s}_q{q}"]=0
w.to_csv(f"{D}/quarters.csv",index=False)
g=pd.read_csv(f"{D}/games.csv"); g=g[g.home_score.notna()]
c=w.merge(g[["game_id","home_score","away_score"]],on="game_id")
c["hs"]=c[[f"h_q{q}" for q in range(1,6)]].sum(axis=1); c["as_"]=c[[f"a_q{q}" for q in range(1,6)]].sum(axis=1)
print(len(w),len(c),"home totals match",(c.hs==c.home_score).mean().round(4),"away",(c.as_==c.away_score).mean().round(4))
print(c[[f"h_q{q}" for q in range(1,5)]].mean().round(2).to_dict(), c[[f"a_q{q}" for q in range(1,5)]].mean().round(2).to_dict())
print(w[w.game_id=="2018_11_KC_LA"].to_string(index=False))
