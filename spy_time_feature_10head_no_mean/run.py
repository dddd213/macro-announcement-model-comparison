"""Paired removal of expanding-mean input. Arguments: daily.csv rates.csv previous_daily_predictions.csv output_dir."""
import argparse
import csv
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn

T, H, D, K = 40, 10, 40, 4
SEEDS = (2026, 2027, 2028)
BATCH, REFIT, REPLAY = 32, 40, 120
INITIAL_EPOCHS = 6
VARIANTS = ('no_mean60','no_mean_no_direct_fomc58')

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

class DualAttention(nn.Module):
    def __init__(self,n_features):
        super().__init__()
        # Query uses the last scalar; scalar keys/values have learned lag embeddings.
        self.q0 = nn.Parameter(torch.randn(H,K)*.17)
        self.qx = nn.Parameter(torch.randn(H,K)*.17)
        self.kx = nn.Parameter(torch.randn(H,K)*.17)
        self.vx = nn.Parameter(torch.randn(H,K)*.17)
        self.kpos = nn.Parameter(torch.randn(H,T,K)*.17)
        self.vpos = nn.Parameter(torch.randn(H,T,K)*.17)
        self.time_out=nn.Linear(D,D)
        self.last=nn.Linear(1,D)
        self.feature_id=nn.Embedding(n_features,D)
        nn.init.normal_(self.feature_id.weight,std=.25)
        self.time_norm=nn.LayerNorm(D)
        self.q=nn.Linear(D,D)
        self.k=nn.Linear(D,D)
        self.v=nn.Linear(D,D)
        self.var_out=nn.Linear(D,D)
        self.var_norm=nn.LayerNorm(D)
        self.ff=nn.Sequential(nn.Linear(D,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,D))
        self.final_norm=nn.LayerNorm(D)
        self.head=nn.Linear(D,1)
        nn.init.normal_(self.head.weight,std=.006)
        nn.init.zeros_(self.head.bias)

    def forward(self, history, ids, spy_column, details=False):
        # history: batch, feature, time. Avoid materializing 40-d tokens at every lag.
        last = history[:,:,-1:]
        q = self.q0 + last.unsqueeze(-1)*self.qx
        scalar_scores = (q*self.kx).sum(-1,keepdim=True)*history.unsqueeze(2)
        lag_scores = torch.einsum('bfhd,htd->bfht',q,self.kpos)
        time_attn = ((lag_scores+scalar_scores)/math.sqrt(K)).softmax(-1)
        time_scalar = (time_attn*history.unsqueeze(2)).sum(-1,keepdim=True)
        time_embed = torch.einsum('bfht,htd->bfhd',time_attn,self.vpos)+time_scalar*self.vx
        tokens=self.time_norm(self.time_out(time_embed.flatten(2))+self.last(last)+self.feature_id(ids))
        batch,features,_=tokens.shape
        # The final readout uses only the SPY row of this single feature-axis layer.
        # In detail mode materialize all F x F scores; both paths are verified equal.
        query=tokens if details else tokens[:,spy_column:spy_column+1]
        qv=self.q(query).reshape(batch,-1,H,K).transpose(1,2)
        kv=self.k(tokens).reshape(batch,features,H,K).transpose(1,2)
        vv=self.v(tokens).reshape(batch,features,H,K).transpose(1,2)
        var_attn=((qv @ kv.transpose(-1,-2))/math.sqrt(K)).softmax(-1)
        summary=(var_attn @ vv).transpose(1,2).reshape(batch,-1,D)
        fused=self.var_norm(query+self.var_out(summary))
        last_token=fused[:,spy_column] if details else fused[:,0]
        forecast=self.head(self.final_norm(last_token+self.ff(last_token))).flatten()
        if details:
            return forecast,time_attn,var_attn
        return forecast

def get_data(daily,rates):
    rows=read(daily);keys=list(rows[0]);assert len(keys)==60
    dates=np.array([r[keys[0]] for r in rows])
    assert (dates[1:]>dates[:-1]).all()
    raw=np.array([[float(r[k]) for k in keys[1:]] for r in rows])
    price=raw[:,0].copy()
    raw[:,0]=np.log(price)
    flags=raw[:,2].astype(bool)
    decisions={r['event_date']:float(r['target_midpoint_change_bp']) for r in read(rates)}
    assert all(day in decisions for day in dates[flags])
    bp=np.array([decisions[day]/25 if flag else 0. for day,flag in zip(dates,flags)])
    dailyret=100*np.log(price[1:]/price[:-1])
    raw=np.column_stack((raw,bp))
    # Keep exactly the training and evaluation origins of the previous paired run.
    origins=np.arange(40,len(dates)-1)
    assert np.isfinite(raw[1:]).all()
    names=keys[1:]+['actual_fomc_change_25bp']
    return dates,raw,names,origins,dailyret[origins],flags

def batches(values,bs=BATCH):
    return [values[i:i+bs] for i in range(0,len(values),bs)]

def normalized(raw,names,origins,cut):
    # Last fitting origin, not target date. Scale is frozen during subsequent forecasts.
    earlier=raw[1:origins[cut-1]+1]
    mean=earlier.mean(axis=0)
    std=earlier.std(axis=0)
    std[std<1e-7]=1.
    for i,k in enumerate(names):
        binary = np.all((earlier[:,i]==0)|(earlier[:,i]==1))
        if binary or k=='actual_fomc_change_25bp':
            mean[i]=0.;std[i]=1.
    values=np.clip((raw[1:]-mean)/std,-8,8).astype('float32')
    windows=torch.from_numpy(values).unfold(0,T,1)
    assert len(windows)==len(origins)+1
    return windows[:-1],mean,std

def setup(seed,raw_windows,names,variant,target_mean):
    torch.manual_seed(seed)
    # Keep the original embedding table size to preserve initialization of all shared parameters.
    model=DualAttention(61)
    assert len(names)==60 and 'expanding_spy_logreturn_mean_pct' not in names
    with torch.no_grad():model.head.bias.fill_(target_mean)
    active=[i for i in range(len(names)) if variant==VARIANTS[0] or i not in (2,len(names)-1)]
    # Legacy IDs 0..58 are the original predictors, 59 was the removed mean, 60 is the rate change.
    ids=torch.tensor([60 if i == 59 else i for i in active])
    assert 59 not in ids.tolist()
    spy=active.index(names.index('spy_logret_1d'))
    # Unfold is strided. Select features once and keep windows contiguous.
    inputs=raw_windows.index_select(1,torch.tensor(active)).contiguous()
    optim=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01)
    return model,optim,inputs,ids,spy

def train_batches(model,optim,windows,y,ids,spy,indices):
    model.train()
    for batch in batches(indices):
        out=model(windows[batch],ids,spy)
        loss=(out-y[batch]).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            raise ArithmeticError('Nonfinite gradient')
        optim.step()

@torch.inference_mode()
def predict(model,windows,ids,spy,indices):
    model.eval()
    return np.concatenate([model(windows[b],ids,spy).numpy() for b in batches(indices)])

def check_network(net,windows,ids,spy):
    net.eval()
    a=net(windows[:2],ids,spy)
    b,t,v=net(windows[:2],ids,spy,details=True)
    assert t.shape==(2,len(ids),H,T) and v.shape==(2,H,len(ids),len(ids))
    assert torch.allclose(a,b,atol=1e-6)
    assert torch.allclose(t.sum(-1),torch.ones_like(t[:,:,:,0]),atol=1e-6)
    assert torch.allclose(v.sum(-1),torch.ones_like(v[:,:,:,0]),atol=1e-6)
    g1=torch.autograd.grad(a.sum(),(net.kpos,net.k.weight))
    g2=torch.autograd.grad(b.sum(),(net.kpos,net.k.weight))
    assert all(torch.isfinite(p).all() and torch.allclose(p,q,atol=1e-5) for p,q in zip(g1,g2))

def main():
    parser=argparse.ArgumentParser(__doc__)
    for arg in ('daily','rates','baseline','out'):parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    o=args.out;o.mkdir(exist_ok=True,parents=True)
    dates,raw,names,origins,yv,flag=get_data(args.daily,args.rates)
    yt=torch.tensor(yv,dtype=torch.float32)
    targets=dates[origins+1]
    start=np.searchsorted(targets,'2021-01-01')
    prior=read(args.baseline)
    assert len(prior)==len(yv)-start
    assert [r['target'] for r in prior]==list(targets[start:])
    assert [r['origin'] for r in prior]==list(dates[origins[start:]])
    assert np.allclose([float(r['actual_return_pct']) for r in prior],yv[start:],rtol=0,atol=1e-11)
    epochs=INITIAL_EPOCHS
    assert np.array_equal(flag[origins[start:]].astype(int),[int(r['fomc_at_origin']) for r in prior])
    windows,mean,std=normalized(raw,names,origins,start)
    histories=[];pred_cols={};maps=[];time_maps=[]
    write(o/'input_scaling.csv',[dict(feature=n,center=m,scale=s) for n,m,s in zip(names,mean,std)])
    for seed in SEEDS:
        for variant in VARIANTS:
            model,opt,win,ids,spy=setup(seed,windows,names,variant,yv[:start].mean())
            if seed==SEEDS[0]:
                check_network(model,win,ids,spy)
            rng=np.random.default_rng(seed)
            for epoch in range(epochs):
                train_batches(model,opt,win,yt,ids,spy,rng.permutation(start))
            preds=[]
            for k in opt.param_groups:k['lr']=.00015
            for step,ix in enumerate(range(start,len(yv),REFIT)):
                stop=min(ix+REFIT,len(yv))
                assert targets[ix-1]==dates[origins[ix]]
                if step:
                    newly=np.arange(ix-REFIT,ix)
                    replay=rng.choice(ix-REFIT,REPLAY,replace=False)
                    train_batches(model,opt,win,yt,ids,spy,rng.permutation(np.r_[newly,replay]))
                ind=np.arange(ix,stop)
                forecast=predict(model,win,ids,spy,ind);preds.extend(forecast)
                histories.append(dict(seed=seed,variant=variant,block=step+1,
                     last_known_target=targets[ix-1],first_forecast=targets[ix],last_forecast=targets[stop-1],
                     eligible_labeled_examples=ix,examples_used_this_update=start*epochs if step==0 else REFIT+REPLAY))
                if step%12==0 or stop==len(yv):print(f'forecast {seed} {variant} {step+1}/36',flush=True)
                if seed==SEEDS[0] and variant==VARIANTS[0]:
                    # Per-head weights for the 45 decision-close forecasts. No extra model fitting.
                    matched=ind[flag[origins[ind]]]
                    if len(matched):
                        with torch.inference_mode():
                            out,t,v=model(win[matched],ids,spy,details=True)
                        assert np.allclose(out.numpy(),forecast[matched-ix],atol=2e-6)
                        for r,j in enumerate(matched):
                            for h in range(H):
                                maps.append(dict(origin=dates[origins[j]],head=h+1,**dict(zip(names,v[r,h,spy].numpy()))))
                                time_maps.append(dict(origin=dates[origins[j]],head=h+1,**{
                                    f'lag_{T-1-l}':float(value) for l,value in enumerate(t[r,spy,h].numpy())}))
            preds=np.array(preds)
            assert np.isfinite(preds).all()
            pred_cols[f'{variant}_{seed}']=preds
            active_names=[names[-1] if j==60 else names[j] for j in ids.tolist()]
            torch.save(dict(state=model.state_dict(),feature_ids=ids,features=active_names,embedding_rows=61,seed=seed,
                            lookback=T,heads=H,width=D,initial_epochs=epochs,last_model_label_cutoff=str(histories[-1]['last_known_target'])),
                       o/f'{variant}_{seed}.pt')
    write(o/'forecast_windows.csv',histories)
    write(o/'announcement_day_feature_attention.csv',maps)
    write(o/'announcement_day_spy_temporal_attention.csv',time_maps)
    for variant in VARIANTS:
        pred_cols[variant+'_ensemble']=np.mean([pred_cols[f'{variant}_{s}'].astype('float64') for s in SEEDS],axis=0)
    existing=['past_mean_daily','ols_spy_20days','ridge_with_bp','full61_ensemble','no_direct_fomc59_ensemble']
    results=[]
    for i,r in enumerate(prior):
        row={k:r[k] for k in ['origin','target','fomc_at_origin','actual_return_pct']+existing}
        row.update({k:float(p[i]) for k,p in pred_cols.items()});results.append(row)
    write(o/'daily_predictions.csv',results)
    errors={name:np.array([float(r[name]) for r in results])-yv[start:] for name in existing+list(pred_cols)}
    stats=[]; diffs=[]; rng=np.random.default_rng(2026)
    for scope,idx,block in [('all',np.arange(len(results)),40),('fomc_next_close',np.flatnonzero(flag[origins[start:]]),4)]:
        for name,err in errors.items():
            e=err[idx]
            stats.append(dict(scope=scope,model=name,n=len(e),mse=np.mean(e**2),mae=np.mean(abs(e))))
        starts=rng.integers(0,len(idx)-block+1,(3000,int(np.ceil(len(idx)/block))))
        bs=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:len(idx)]
        comparisons=[
            ('no_mean60_ensemble','full61_ensemble'),
            ('no_mean_no_direct_fomc58_ensemble','no_direct_fomc59_ensemble'),
            ('no_mean60_ensemble','no_mean_no_direct_fomc58_ensemble'),
            ('no_mean60_ensemble','past_mean_daily'),
            ('no_mean60_ensemble','ols_spy_20days'),
            ('no_mean60_ensemble','ridge_with_bp')]
        for model,baseline in comparisons:
            diff=errors[model][idx]**2-errors[baseline][idx]**2
            lo,hi=np.quantile(diff[bs].mean(1),[.025,.975])
            diffs.append(dict(scope=scope,model=model,compared_to=baseline,mse_difference=diff.mean(),interval_lo=lo,interval_hi=hi))
    write(o/'out_of_sample_errors.csv',stats)
    write(o/'error_differences.csv',diffs)
    print('Completed',len(results),'origins; shared initial epochs',epochs,flush=True)

if __name__=='__main__':main()
