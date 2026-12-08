"""Evaluate total, overnight and next-session forecasts and fit prequential MP1 residual corrections.
Arguments: baseline_folder joined_input.csv result_folder."""
import argparse
import csv
from pathlib import Path
import numpy as np

SEEDS=(2026,2027,2028)
SEGMENTS=('total','night','day')
ARCHIVED_RESULT_NAMES = {
    'daily_predictions.csv': '일별_예측.csv',
    'actual_returns.csv': '실제수익률.csv',
    'performance_by_segment.csv': '구간별_성능.csv',
    'paired_error_differences.csv': '짝지은_오차차이.csv',
    'residual_correction_coefficients.csv': '단순보정_구간별계수.csv',
}

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def read_result(folder, name):
    path = folder / name
    archived_path = folder / ARCHIVED_RESULT_NAMES[name]
    if not path.is_file() and archived_path.is_file():
        path = archived_path
    return read(path)

def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_ensemble(root,stage,task,variant,aligned):
    cols=('total',) if task=='total' else ('night','day')
    pred=[]
    for seed in SEEDS:
        rr=read(root/'fits'/f'{stage}_{task}_{variant}_{seed}.csv')
        assert len(rr)==len(aligned)
        assert all((x['target'],x['origin'],int(x['event']))==(y['target'],y['origin'],int(y['event'])) for x,y in zip(rr,aligned))
        pred.append(np.array([[float(x[k]) for k in cols] for x in rr]))
    return np.mean(pred,axis=0),np.stack(pred)

def rolling_ols_and_means(bars,reference):
    close=np.array([float(r['adjusted_close']) for r in bars]);op=np.array([float(r['adjusted_open']) for r in bars])
    real=np.column_stack((100*np.log(op[1:]/close[:-1]),100*np.log(close[1:]/op[1:])))
    lr=np.r_[np.nan,100*np.diff(np.log(close))]
    orig=np.arange(39,len(bars)-1);calendar=np.array([r['date'] for r in bars])
    x=np.stack([lr[i-19:i+1] for i in orig]);y=real[orig]
    cut=np.searchsorted(calendar[orig+1],'2021-01-01');pred=[]
    for start in range(cut,len(orig),40):
        end=min(start+40,len(orig));a=x[:start];center=a.mean(0);std=a.std(0)
        ybar=y[:start].mean(0)
        coef=np.linalg.lstsq((a-center)/std,y[:start]-ybar,rcond=1e-7)[0]
        pred.extend(ybar+(x[start:end]-center)/std@coef)
    pred=np.array(pred)
    means=real.cumsum(0)[orig[cut:]-1]/orig[cut:,None]
    assert np.allclose(pred.sum(1),[float(r['ols_spy_20days']) for r in reference],rtol=0,atol=1e-7)
    assert np.allclose(means.sum(1),[float(r['past_mean_daily']) for r in reference],rtol=0,atol=1e-9)
    return pred,means

def main():
    ap=argparse.ArgumentParser()
    for k in ('baseline','joined','root'):ap.add_argument(k,type=Path)
    args=ap.parse_args();p=args.root
    real=read_result(p, 'actual_returns.csv')
    cal=[r for r in real if '2018'<=r['target']<'2021'];test=[r for r in real if r['target']>='2021']
    before=read_result(args.baseline, 'daily_predictions.csv')
    assert [r['target'] for r in before]==[r['target'] for r in test]
    bars=read(args.joined);bar_bydate={r['date']:r for r in bars}
    predictions={s:{} for s in SEGMENTS}
    seed_predictions={};seed_summary=[]
    actual={s:np.array([float(r[s]) for r in test]) for s in SEGMENTS}
    assert np.allclose(actual['night']+actual['day'],actual['total'],rtol=0,atol=1e-12)
    event=np.array([bool(int(r['event'])) for r in test]);assert len(test)==1432 and event.sum()==45
    predictions['total']['A']=np.array([float(r['no_mean60_ensemble']) for r in before])
    seed_predictions['total','A']=np.array([[float(r[f'no_mean60_{s}']) for r in before] for s in SEEDS])
    for variant in ('A','B','C'):
        ens,ind=load_ensemble(p,'test','parts',variant,test)
        for j,k in enumerate(('night','day')):
            predictions[k][variant]=ens[:,j];seed_predictions[k,variant]=ind[:,:,j]
        if variant!='A':
            ens,ind=load_ensemble(p,'test','total',variant,test)
            predictions['total'][variant]=ens[:,0];seed_predictions['total',variant]=ind[:,:,0]

    warm_total,_=load_ensemble(p,'cal','total','A',cal)
    warm_parts,_=load_ensemble(p,'cal','parts','A',cal)
    warm_base=np.column_stack([warm_total,warm_parts])
    warm_truth=np.array([[float(r[k]) for k in SEGMENTS] for r in cal])
    # Forecasts generated without access to the response are the only training errors for beta.
    stack=cal+test
    full_x=np.array([float(bar_bydate[r['origin']]['mp1_bp'] or 0) for r in stack])
    full_event=np.array([bool(int(r['event'])) for r in stack])
    full_resid=np.vstack((warm_truth-warm_base,np.column_stack([actual[k]-predictions[k]['A'] for k in SEGMENTS])))
    assert sum(full_event[:len(cal)])==23
    base=np.column_stack([predictions[k]['A'] for k in SEGMENTS])
    adjusted=base.copy();coefs=[]
    for start in range(0,len(test),40):
        stop=min(start+40,len(test));cut=len(cal)+start
        indices=np.flatnonzero(full_event[:cut])
        assert stack[cut-1]['target']==test[start]['origin']
        assert max(stack[i]['target'] for i in indices)<=test[start]['origin']
        x=full_x[indices];denom=x@x;assert denom>0
        coef=(x@full_resid[indices])/denom
        adjusted[start:stop]+=full_x[cut:cut+stop-start,None]*coef
        coefs.append(dict(first_target=test[start]['target'],last_target=test[stop-1]['target'],
                    last_event_target=stack[indices[-1]]['target'],effective_events=len(indices),
                    **{f'beta_{s}_return_pp_per_bp':float(v) for s,v in zip(SEGMENTS,coef)}))
    assert np.array_equal(adjusted[~event],base[~event])
    write(p/'residual_correction_coefficients.csv',coefs)
    ols,means=rolling_ols_and_means(bars,before)
    for k,s in enumerate(SEGMENTS):
        pred=predictions[s];pred['A_plus_beta_MP1']=adjusted[:,k]
        if s=='total':
            pred['historical_mean']=np.array([float(r['past_mean_daily']) for r in before])
            pred['ols20']=np.array([float(r['ols_spy_20days']) for r in before])
        else:
            pred['historical_mean']=means[:,k-1];pred['ols20']=ols[:,k-1]
    perday=[]
    for i,row in enumerate(test):
        rec={k:row[k] for k in ('origin','target','event')};b=bar_bydate[row['origin']]
        rec.update(mp1_bp=b['mp1_bp'],ois1y_bp=b['ois1y_bp'])
        for s in SEGMENTS:
            rec['actual_'+s]=actual[s][i]
            for k,v in predictions[s].items(): rec[k+'_'+s]=v[i]
        perday.append(rec)
    write(p/'daily_predictions.csv',perday)
    stats=[];intervals=[];rng=np.random.default_rng(2026)
    for scope,idx,block in [('all',np.arange(len(test)),40),('fomc_next_close',np.flatnonzero(event),4)]:
        n=len(idx);starts=rng.integers(0,n-block+1,(3000,int(np.ceil(n/block))))
        bs=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:n]
        for s in SEGMENTS:
            risk={}
            for name,forecast in predictions[s].items():
                err=forecast[idx]-actual[s][idx];assert np.isfinite(err).all()
                risk[name]=err**2
                stats.append(dict(scope=scope,segment=s,model=name,n=n,mse=np.mean(err**2),mae=np.abs(err).mean()))
            for variant in ('A','B','C'):
                for seed,pred in zip(SEEDS,seed_predictions[s,variant]):
                    err=pred[idx]-actual[s][idx]
                    seed_summary.append(dict(scope=scope,segment=s,variant=variant,seed=seed,n=n,mse=np.mean(err**2),mae=np.abs(err).mean()))
            for name,control in [('B','A'),('C','B'),('C','A'),('A_plus_beta_MP1','A'),('B','A_plus_beta_MP1'),
                                 ('A','historical_mean'),('B','historical_mean'),('C','historical_mean'),
                                 ('A','ols20'),('B','ols20'),('C','ols20'),('A_plus_beta_MP1','ols20'),
                                 ('A_plus_beta_MP1','historical_mean')]:
                diff=risk[name]-risk[control]
                lo,hi=np.quantile(diff[bs].mean(1),[.025,.975])
                intervals.append(dict(scope=scope,segment=s,model=name,comparison=control,
                                     difference=diff.mean(),interval_low=lo,interval_high=hi))
    write(p/'performance_by_segment.csv',stats);write(p/'paired_error_differences.csv',intervals)
    write(p/'performance_by_seed.csv',seed_summary)
    print('Scored',len(perday),'paired days and',int(event.sum()),'post-announcement sessions.')
if __name__=='__main__':main()
