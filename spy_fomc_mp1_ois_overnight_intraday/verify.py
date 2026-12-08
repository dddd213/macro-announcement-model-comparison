import argparse
import math
from pathlib import Path
import numpy as np
import torch
import train
from evaluate import read, load_ensemble, read_result

def main():
    ap=argparse.ArgumentParser()
    for k in ('baseline','daily','rates','joined','out'):ap.add_argument(k,type=Path)
    a=ap.parse_args()
    base=train.load_base(a.baseline)
    dates,raw,names,orig,ys,events,newwins=train.inputs(base,a.daily,a.rates,a.joined)
    cut=np.searchsorted(dates[orig+1],'2021-01-01')
    origw,_,_=base.normalized(raw,names,orig,cut)
    w=torch.cat([origw[-40:],newwins[-40:]],dim=1)
    bars={r['date']:r for r in read(a.joined)}
    daily=read_result(a.out, 'daily_predictions.csv')
    prior=read_result(a.baseline, 'daily_predictions.csv')
    assert len(daily)==1432
    meetings=[r for r in daily if r['event']=='1'];assert len(meetings)==45
    for row,old in zip(daily,prior):
        assert row['origin']==old['origin'] and row['target']==old['target']
        n=100*math.log(float(bars[row['target']]['adjusted_open'])/float(bars[row['origin']]['adjusted_close']))
        d=100*math.log(float(bars[row['target']]['adjusted_close'])/float(bars[row['target']]['adjusted_open']))
        assert abs(n-float(row['actual_night']))<1e-12 and abs(d-float(row['actual_day']))<1e-12
        assert abs(d+n-float(row['actual_total']))<1e-12
        if row['event']=='0':
            assert all(float(row['A_'+s])==float(row['A_plus_beta_MP1_'+s]) for s in train.AXES['total']+train.AXES['parts'])
    metrics=read_result(a.out, 'performance_by_segment.csv');assert len(metrics)==36
    for metric in metrics:
        obs=daily if metric['scope']=='all' else meetings
        seg=metric['segment']
        err=[float(r[metric['model']+'_'+seg])-float(r['actual_'+seg]) for r in obs]
        assert len(obs)==int(metric['n'])
        assert abs(sum(i*i for i in err)/len(err)-float(metric['mse']))<1e-11
        assert abs(sum(map(abs,err))/len(err)-float(metric['mae']))<1e-11
    lookup={(v['scope'],v['segment'],v['model']):float(v['mse']) for v in metrics}
    for r in read_result(a.out, 'paired_error_differences.csv'):
        d=lookup[r['scope'],r['segment'],r['model']]-lookup[r['scope'],r['segment'],r['comparison']]
        assert abs(d-float(r['difference']))<1e-11
    torch.set_num_threads(2)
    checkpoints=sorted((a.out/'fits').glob('test_*.pt'));assert len(checkpoints)==15
    assert len(list((a.out/'fits').glob('*.csv')))==21
    for checkpoint in checkpoints:
        info=torch.load(checkpoint,map_location='cpu',weights_only=True)
        task=info['task'];variant=checkpoint.stem.split('_')[2];seed=info['seed']
        m,ids,_=train.init(base,seed,task,variant,ys[task][:cut])
        assert torch.equal(ids,info['ids']) and 'expanding_spy_logreturn_mean_pct' not in info['features']
        m.load_state_dict(info['state']);x=w[:,:len(ids)].contiguous()
        preds=train.predict(base,m,x,ids,names.index('spy_logret_1d'),np.arange(len(w)-3,len(w)),len(train.AXES[task]))
        rec=read(checkpoint.with_suffix('.csv'))[-3:]
        for i,r in enumerate(rec):
            assert r['target']==daily[i-3]['target'] and info['label_cutoff']<r['target']
            assert np.allclose(preds[i],[float(r[k]) for k in train.AXES[task]],rtol=0,atol=3e-6)
    # Reconstruct coefficient estimates with explicit date selection for each refit.
    alltruth=read_result(a.out, 'actual_returns.csv')
    cal=[r for r in alltruth if '2018'<=r['target']<'2021']
    pre_total,_=load_ensemble(a.out,'cal','total','A',cal);pre_parts,_=load_ensemble(a.out,'cal','parts','A',cal)
    history=[]
    for i,r in enumerate(cal):
        if r['event']=='1':
            history.append((r['target'],float(bars[r['origin']]['mp1_bp']),
              np.array([float(r[k]) for k in ('total','night','day')])-np.r_[pre_total[i],pre_parts[i]]))
    coefs=read_result(a.out, 'residual_correction_coefficients.csv')
    for b,c in enumerate(coefs):
        sample=daily[40*b:40*(b+1)]; days=[h[0] for h in history]
        assert len(days)==int(c['effective_events']) and max(days)<=sample[0]['origin']
        x=np.array([h[1] for h in history]);err=np.stack([h[2] for h in history])
        beta=np.linalg.lstsq(x[:,None],err,rcond=None)[0][0]
        assert np.allclose(beta,[float(c['beta_'+s+'_return_pp_per_bp']) for s in ('total','night','day')])
        for r in sample:
            if r['event']=='1':
                mp=float(bars[r['origin']]['mp1_bp'])
                for j,s in enumerate(('total','night','day')):
                    assert abs(float(r['A_plus_beta_MP1_'+s])-float(r['A_'+s])-beta[j]*mp)<1e-11
                history.append((r['target'],mp,np.array([float(r['actual_'+s])-float(r['A_'+s]) for s in ('total','night','day')])))
    print('Verified 15 reloaded checkpoints, 21 runs, 36 metric rows, all 1,432 return identities, 45 event outcomes and 36 historical beta fits.')
if __name__=='__main__':main()
