import sys; sys.path.insert(0, sys.argv[1])
import benchmark as bm, pandas as pd, numpy as np, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
root=Path(sys.argv[1]); key=sys.argv[2]; scen=sys.argv[3]; rep=int(sys.argv[4]); cut=float(sys.argv[5])
MODELS=["Sqrt Gaussian GP","Tweedie GP","Tweedie GPBoost"]
FAM=["sqrt_gaussian","tweedie","tweedie_boosted"]
d=pd.read_csv(root/'data'/f'{key}.csv') if (root/'data'/f'{key}.csv').exists() else pd.read_csv(root/'data/radar_panels'/f'{key}.csv')
splits={}
for date,day in d.groupby('date'):
    for sc,r,tr,te in bm.split_day(key,day):
        if sc==scen and r==rep: splits[date]=(tr,te)
def job(args):
    date,exclude=args
    tr,te=splits[date]
    frames=[f[0] for k,f in splits.items() if k!=date]
    if exclude:
        ids=set(te.station); frames=[f[~f.station.isin(ids)] for f in frames]
    pooled={}
    for fam in FAM:
        try:
            res=bm.pooled_kernel(frames,fam,None,bm.FEATURES)
        except bm.FIT_ERRORS: continue
        if res is None: continue
        pooled[fam]=res[0]
        if res[2] is not None: pooled[f'{fam}_power']=res[2]
    vals,_=bm.run_one([key,date,scen,rep,tr,te,MODELS,None,False,pooled,bm.FEATURES])
    return vals
def job2(args):
    # recorded-zero probability from samples, original pooling
    date=args
    tr,te=splits[date]; frames=[f[0] for k,f in splits.items() if k!=date]
    pooled={}
    for fam in FAM:
        try: res=bm.pooled_kernel(frames,fam,None,bm.FEATURES)
        except bm.FIT_ERRORS: continue
        if res is None: continue
        pooled[fam]=res[0]
        if res[2] is not None: pooled[f'{fam}_power']=res[2]
    x,z=tr[bm.FEATURES].to_numpy(float),te[bm.FEATURES].to_numpy(float); y=tr.rain_mm.to_numpy()
    out=[]
    for m in MODELS:
        seed=bm.seed(f"{key}|{date}|{scen}|{rep}|{m}")
        try:
            mean,s,p0=bm.predict(m,x,y,z,np.random.default_rng(seed),None,pooled=pooled)
        except bm.FIT_ERRORS: continue
        prec=np.maximum(p0, np.mean(s<cut,axis=0)) if m!="Sqrt Gaussian GP" else np.mean(s<cut,axis=0)
        # Tweedie: exact p0 plus sample share in (0,cut)
        if m!="Sqrt Gaussian GP": prec=p0+np.mean((s>0)&(s<cut),axis=0)
        for st,obs,a,b in zip(te.station,te.rain_mm,p0,prec): out.append((date,m,st,obs,a,b))
    return out
def ece(p,o,bins=10):
    b=np.minimum((p*bins).astype(int),bins-1); df=pd.DataFrame(dict(b=b,p=p,o=o))
    g=df.groupby('b').agg(p=('p','mean'),o=('o','mean'),n=('p','size'))
    return float((g.n*(g.p-g.o).abs()).sum()/g.n.sum())
if __name__=='__main__':
    t=time.time()
    with ProcessPoolExecutor(4) as ex:
        A=[v for vs in ex.map(job,[(dt,False) for dt in splits]) for v in vs]
        B=[v for vs in ex.map(job,[(dt,True) for dt in splits]) for v in vs]
        C=[v for vs in ex.map(job2,list(splits)) for v in vs]
    cols=["key","date","scenario","repeat","model","station","rain_mm","mean_mm","p_zero","crps","nearest_km","dry","n_train","seconds","status"]
    for lab,R in (("original",A),("exclude test IDs",B)):
        f=pd.DataFrame([r[:15] for r in R],columns=cols)
        f["dry0"]=f.rain_mm.eq(0)
        for m,g in f.groupby('model'):
            daily=g.groupby('date').agg(crps=('crps','mean'),br=('p_zero',lambda s:0))
            br=((g.p_zero-g.dry0)**2).groupby(g.date).mean().mean()
            print(lab,m,'CRPS %.4f'%g.groupby('date').crps.mean().mean(),'Brier0 %.4f'%br,'ECE %.3f'%ece(g.p_zero.values,g.dry0.values.astype(float)))
    c=pd.DataFrame(C,columns=["date","model","station","obs","p0","prec"])
    for m,g in c.groupby('model'):
        o=(g.obs==0).astype(float).values
        print('recorded-zero',m,'ECE P(Y=0) %.3f'%ece(g.p0.values,o),'ECE P(Y<%.3f) %.3f'%(cut,ece(g.prec.values,o)),
              'Brier %.4f -> %.4f'%(((g.p0-o)**2).mean(),((g.prec-o)**2).mean()))
    print('seconds',round(time.time()-t))
