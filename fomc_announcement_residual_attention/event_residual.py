"""Point-in-time event-memory forecasts. Arguments: daily.csv decisions.csv previous_daily_predictions.csv output_dir."""
import csv
import sys
from pathlib import Path
import numpy as np

GAMMAS = (0.0, 0.5, 1.0)
HALF_LIFE = 504
REFIT = 40

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def messages(events, changes, vix, residual):
    # Each row concerns an announcement close. Only strictly earlier announcements
    # whose next close has already occurred may contribute their realized residual.
    z = np.zeros((len(events),len(GAMMAS)))
    for i,t in enumerate(events[1:],1):
        past=events[:i]
        assert np.all(past+1 <= t)
        market_distance=np.abs(np.log(vix[t]/vix[past]))
        age_penalty=np.log(2)*(t-past)/HALF_LIFE
        for k,gamma in enumerate(GAMMAS):
            score=-market_distance-age_penalty-gamma*np.abs(changes[i]-changes[:i])/25
            weights=np.exp(score-score.max());weights/=weights.sum()
            z[i,k]=weights@residual[past]
    return z

def train(residual,z):
    # Box-constrained least squares at each rate-sensitivity value. Equal errors
    # choose the simplest sensitivity (zero first). No intercept in the correction.
    power=(z*z).sum(axis=0)
    numer=z.T@residual
    strength=np.clip(np.divide(numer,power,out=np.zeros_like(numer),where=power>0),0,1)
    mse=np.mean((residual[:,None]-z*strength)**2,axis=0)
    best=int(np.argmin(mse))
    return strength,best

def main():
    dayfile,ratefile,oldfile,out=map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    raw=read(dayfile); old=read(oldfile); rates=read(ratefile)
    d,p,v,e=list(raw[0])[:4]
    dates=np.array([row[d] for row in raw])
    prices=np.array([float(row[p]) for row in raw])
    vix=np.array([float(row[v]) for row in raw])
    flag=np.array([bool(int(row[e])) for row in raw])
    assert np.all(dates[1:]>dates[:-1])
    next_r=100*np.log(prices[1:]/prices[:-1])
    mean=np.r_[np.nan,next_r.cumsum()/np.arange(1,len(prices))]
    residual=next_r-mean[:-1]
    bp={row['event_date']:float(row['target_midpoint_change_bp']) for row in rates}
    events=np.flatnonzero(flag[:-1])
    changes=np.array([bp[dates[t]] for t in events])
    z=messages(events,changes,vix,residual)
    cut=int(np.searchsorted(dates,old[0]['origin']))
    origins=np.arange(cut,len(prices)-1)
    assert [str(dates[t]) for t in origins]==[row['origin'] for row in old]
    assert [str(dates[t+1]) for t in origins]==[row['target'] for row in old]
    assert np.allclose(mean[origins],[float(row['past_mean_daily']) for row in old],rtol=0,atol=1e-11)
    assert np.allclose(next_r[origins],[float(row['actual_return_pct']) for row in old],rtol=0,atol=1e-11)
    pred=np.tile(mean[origins,None],(1,2))
    fits=[]; event_lookup={t:i for i,t in enumerate(events)}
    for start in range(0,len(origins),REFIT):
        os=origins[start:start+REFIT]
        known=(events>=39)&(events+1<=os[0])
        strength,best=train(residual[events[known]],z[known])
        fits.append(dict(first_target=dates[os[0]+1],last_target=dates[os[-1]+1],
                         earlier_training_events=int(known.sum()),gamma=GAMMAS[best],
                         strength=float(strength[best]),strength_no_bp=float(strength[0])))
        for off,t in enumerate(os):
            if t not in event_lookup:
                continue
            i=event_lookup[t]
            pred[start+off,0]+=strength[0]*z[i,0]
            pred[start+off,1]+=strength[best]*z[i,best]
    assert np.all(pred[~flag[origins]]==mean[origins[~flag[origins]],None])
    traj=[]
    for i,r in enumerate(old):
        traj.append({k:r[k] for k in ['origin','target','fomc_at_origin','actual_return_pct',
                                      'past_mean_daily','ols_spy_20days','graph_ten_mean']}
                    |dict(event_memory_no_bp=pred[i,0],event_memory_bp=pred[i,1]))
    write(out/'daily_predictions.csv',traj);write(out/'coefficients_by_period.csv',fits)
    y=next_r[origins]; mask=flag[origins]
    all_models=list(traj[0])[4:]
    stats=[]; diffrows=[]
    rng=np.random.default_rng(20261125)
    for label,inds,block in [('all',np.arange(len(y)),40),('fomc_next_close',np.flatnonzero(mask),4)]:
        starts=rng.integers(0,len(inds)-block+1,(3000,int(np.ceil(len(inds)/block))))
        samples=(starts[:,:,None]+np.arange(block)).reshape(3000,-1)[:,:len(inds)]
        risk={}
        for name in all_models:
            err=np.array([float(q[name]) for q in traj])[inds]-y[inds]
            risk[name]=err**2
            stats.append(dict(scope=label,model=name,n=len(inds),mse=np.mean(err**2),mae=np.abs(err).mean()))
        for name in all_models[:-1]:
            delta=risk['event_memory_bp']-risk[name]
            lo,hi=np.quantile(delta[samples].mean(axis=1),[.025,.975])
            diffrows.append(dict(scope=label,comparison=name,mse_difference=delta.mean(),interval_lo=lo,interval_hi=hi))
    write(out/'errors_by_model.csv',stats);write(out/'error_differences.csv',diffrows)

if __name__=='__main__':
    main()
