import sys; root=sys.argv[1]; sys.path.insert(0, root); sys.path.insert(0, root+'/simulation')
import simulate as sim, benchmark as bm, numpy as np, pandas as pd
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
MODELS=["Sqrt Gaussian GP","Tweedie GP","Tweedie GPBoost"]; FAM=["sqrt_gaussian","tweedie","tweedie_boosted"]
REPS=int(sys.argv[2]); CUT=0.05
def run(cell):
    pars=sim.parameters(cell)
    frames=[sim.simulate_field(cell,pars,f"calibration{i}",cell.n_train)[0] for i in range(sim.CALIBRATION_FIELDS)]
    pooled={}
    for fam in FAM:
        try: res=bm.pooled_kernel(frames,fam,None,sim.FEATURES)
        except bm.FIT_ERRORS: continue
        if res is None: continue
        pooled[fam]=res[0]
        if res[2] is not None: pooled[f'{fam}_power']=res[2]
    out=[]
    for r in range(REPS):
        tr,te=sim.simulate_field(cell,pars,r,cell.n_train)
        if np.ptp(tr.rain_mm)<1e-12: continue
        x,z=tr[sim.FEATURES].to_numpy(float),te[sim.FEATURES].to_numpy(float); y=tr.rain_mm.to_numpy()
        for m in MODELS:
            try:
                mean,s,p0=bm.predict(m,x,y,z,np.random.default_rng(bm.seed(f"{cell.cell}|{r}|{m}")),None,pooled=pooled)
                bm.check_prediction(mean,s,p0,max(250,3*y.max()))
            except bm.FIT_ERRORS: continue
            prec=np.mean(s<CUT,axis=0) if m=="Sqrt Gaussian GP" else p0+np.mean((s>0)&(s<CUT),axis=0)
            for o,a,b in zip(te.rain_mm,p0,prec): out.append((cell.cell,r,m,o,a,b))
    return out
if __name__=='__main__':
    t=sim.cells()
    jobs=[SimpleNamespace(**c) for c in t.to_dict('records')]
    rows=[]
    with ProcessPoolExecutor(4) as ex:
        for i,o in enumerate(ex.map(run,jobs)): rows+=o; print(i,flush=True)
    pd.DataFrame(rows,columns=['cell','rep','model','obs','p0','prec']).to_csv(sys.argv[3],index=False)
    # Per-cell ECE and Brier score of P(Y=0) (e0, b0) and of P(Y<0.05) (eR, bR) against recorded zeros.
    c = pd.read_csv(sys.argv[3]); c['o'] = (c.obs == 0).astype(float)
    def ece(p, o, bins=10):
        b = np.minimum((p * bins).astype(int), bins - 1)
        g = pd.DataFrame(dict(b=b, p=p, o=o)).groupby('b').agg(p=('p', 'mean'), o=('o', 'mean'), n=('p', 'size'))
        return float((g.n * (g.p - g.o).abs()).sum() / g.n.sum())
    out = [(cell, m, ece(g.p0.values, g.o.values), ece(g.prec.values, g.o.values),
            ((g.p0 - g.o) ** 2).mean(), ((g.prec - g.o) ** 2).mean()) for (cell, m), g in c.groupby(['cell', 'model'])]
    pd.DataFrame(out, columns=['cell', 'model', 'e0', 'eR', 'b0', 'bR']).to_csv(
        sys.argv[3].replace('.csv', '_summary.csv'), index=False)
