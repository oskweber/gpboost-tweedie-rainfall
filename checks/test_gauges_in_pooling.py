import sys; sys.path.insert(0, sys.argv[1])
import benchmark as bm, pandas as pd, numpy as np
from pathlib import Path
root=Path(sys.argv[1])
paths=sorted((root/'data').glob('*.csv'))+sorted((root/'data/radar_panels').glob('*.csv'))
for path in paths:
    d=pd.read_csv(path)
    if 'sic_split' in d or d.date.nunique()<2: continue
    print(path.stem, 'min positive', d.rain_mm[d.rain_mm>0].min(), 'share of wet <0.3:', round((d.rain_mm[d.rain_mm>0]<0.3).mean(),3))
    splits={}
    for date,day in d.groupby('date'):
        for sc,rep,tr,te in bm.split_day(path.stem,day):
            splits[(sc,rep,date)]=(set(tr.station),set(te.station))
    tot=leak=0; dates_leak=[]
    for (sc,rep,date),(tr,te) in splits.items():
        others=set().union(*[splits[k][0] for k in splits if k[0]==sc and k[1]==rep and k[2]!=date])
        tot+=len(te); n=len(te&others); leak+=n
    print('  test station-dates whose station trains on another date:', leak, '/', tot, f'{leak/tot:.1%}')
