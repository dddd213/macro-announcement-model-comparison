"""Paired A/B/C walk-forward forecasts. Paths: previous_experiment daily.csv rates.csv joined.csv output.
A = actual decision (no expanding mean), B = A + MP1, C = B + 1-year OIS change."""
import argparse
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from evaluate import read_result

VARIANTS=('A','B','C')
SEEDS=(2026,2027,2028)
AXES={'total':('total',),'parts':('night','day')}

def load_base(path):
    spec=importlib.util.spec_from_file_location('base_model',path/'run.py')
    base=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True
    spec.loader.exec_module(base)
    return base

def inputs(base,daily,rates,joined):
    dates,raw,names,orig,total,flag=base.get_data(daily,rates)
    records=base.read(joined)
    assert list(dates)==[r['date'] for r in records]
    assert np.array_equal(flag,[int(r['regular_fomc']) for r in records])
    opens=np.array([float(r['adjusted_open']) for r in records])
    closes=np.array([float(r['adjusted_close']) for r in records])
    assert np.allclose(closes,np.exp(raw[:,0]),rtol=1e-12)
    signals=np.array([[float(r[k])/5 if r[k] else 0 for k in ('mp1_bp','ois1y_bp')] for r in records],np.float32)
    assert np.isfinite(signals).all() and not signals[~flag].any()
    windows=torch.from_numpy(signals[1:]).unfold(0,40,1)[:-1]
    overnight=100*np.log(opens[orig+1]/closes[orig])
    intraday=100*np.log(closes[orig+1]/opens[orig+1])
    assert np.allclose(overnight+intraday,total,rtol=0,atol=1e-12)
    return dates,raw,names,orig,{'total':total[:,None],'parts':np.stack([overnight,intraday],axis=1)},flag,windows

def init(base,seed,task,variant,target):
    # Reuse the full original initialization. Extra embeddings have their own RNG.
    torch.manual_seed(seed)
    net=base.DualAttention(61)
    g=torch.Generator().manual_seed(seed+1700)
    more=torch.randn((2,base.D),generator=g)*.25
    net.feature_id=nn.Embedding.from_pretrained(torch.cat([net.feature_id.weight.detach(),more]),freeze=False)
    if task=='parts':
        # Two heads share the same representation; no total/overnight observation is an input.
        with torch.random.fork_rng():
            torch.manual_seed(seed+1900)
            net.head=nn.Linear(base.D,2)
            nn.init.normal_(net.head.weight,std=.006)
    with torch.no_grad():net.head.bias.copy_(torch.as_tensor(target.mean(0),dtype=torch.float32))
    count=60+VARIANTS.index(variant)
    ids=torch.tensor([*range(59),*range(60,60+count-59)])
    return net,ids,torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01)

def train_batches(base,net,opt,x,y,ids,spy,index):
    net.train()
    for ix in base.batches(index):
        yh=net(x[ix],ids,spy).reshape(len(ix),y.shape[1])
        loss=(yh-y[ix]).square().mean();opt.zero_grad(set_to_none=True);loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
        assert torch.isfinite(norm)
        opt.step()

@torch.inference_mode()
def predict(base,net,x,ids,spy,idx,dimension):
    net.eval()
    return np.concatenate([net(x[b],ids,spy).reshape(len(b),dimension).numpy() for b in base.batches(idx)])

def run_one(base,args,stage,task,variant,seed,dates,orig,flags,y_all,names,window,start,end):
    key=f'{stage}_{task}_{variant}_{seed}'
    output=args.output/'fits'/f'{key}.csv'
    if output.exists():
        finished=base.read(output)
        assert len(finished)==end-start and finished[-1]['target']==dates[orig[end-1]+1]
        return
    y_np=y_all[task]
    net,ids,opt=init(base,seed,task,variant,y_np[:start])
    # Raw features are in physical column order; token ID 59 is deliberately unused.
    x=window[:,:len(ids),:].contiguous()
    spy=names.index('spy_logret_1d'); rng=np.random.default_rng(seed)
    y=torch.as_tensor(y_np,dtype=torch.float32)
    for epoch in range(6):train_batches(base,net,opt,x,y,ids,spy,rng.permutation(start))
    for group in opt.param_groups:group['lr']=.00015
    rows=[]
    for step,i in enumerate(range(start,end,40)):
        j=min(i+40,end)
        assert dates[orig[i-1]+1]==dates[orig[i]]
        if step:
            replay=rng.choice(i-40,120,replace=False)
            train_batches(base,net,opt,x,y,ids,spy,rng.permutation(np.r_[np.arange(i-40,i),replay]))
        pred=predict(base,net,x,ids,spy,np.arange(i,j),y_np.shape[1])
        assert np.isfinite(pred).all()
        for t,values in zip(orig[i:j],pred):
            rows.append(dict(origin=dates[t],target=dates[t+1],event=int(flags[t]),
                        **{k:float(v) for k,v in zip(AXES[task],values)}))
    base.write(output,rows)
    if stage=='test':
        torch.save(dict(state=net.state_dict(),ids=ids,features=names[:len(ids)],seed=seed,task=task,
                        label_cutoff=str(dates[orig[i]])),args.output/'fits'/f'{key}.pt')
    print('finished',key,len(rows),'forecasts',flush=True)

def main():
    ap=argparse.ArgumentParser()
    for name in ('baseline','daily','rates','joined','output'):ap.add_argument(name,type=Path)
    args=ap.parse_args()
    base=load_base(args.baseline)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    (args.output/'fits').mkdir(exist_ok=True,parents=True)
    dates,raw,names,orig,targets,flags,sw=inputs(base,args.daily,args.rates,args.joined)
    truth=[]
    for i,t in enumerate(orig):
        truth.append(dict(origin=dates[t],target=dates[t+1],event=int(flags[t]),
                total=float(targets['total'][i,0]),night=float(targets['parts'][i,0]),
                day=float(targets['parts'][i,1]),mp1_bp=float(sw[i,0,-1])*5,ois1y_bp=float(sw[i,1,-1])*5))
    base.write(args.output/'actual_returns.csv',truth)
    test=np.searchsorted(dates[orig+1],'2021-01-01')
    warm=np.searchsorted(dates[orig+1],'2018-01-01')
    prior=read_result(args.baseline, 'daily_predictions.csv')
    assert len(prior)==len(orig)-test and [r['target'] for r in prior]==list(dates[orig[test:]+1])
    assert np.allclose([float(r['actual_return_pct']) for r in prior],targets['total'][test:,0],atol=1e-11,rtol=0)
    for stage,start,end,tasks in [
        ('test',test,len(orig),(('total','B'),('total','C'),('parts','A'),('parts','B'),('parts','C'))),
        ('cal',warm,test,(('total','A'),('parts','A')))]:
        base_window,mean,std=base.normalized(raw,names,orig,start)
        window=torch.cat([base_window,sw],dim=1)
        all_names=names+['mp1_statement_5bp','ois1y_statement_5bp']
        base.write(args.output/f'{stage}_scaling.csv',[dict(feature=k,center=float(m),scale=float(s)) for k,m,s in zip(all_names,[*mean,0,0],[*std,1,1])])
        for task,var in tasks:
            for seed in SEEDS:
                run_one(base,args,stage,task,var,seed,dates,orig,flags,targets,all_names,window,start,end)
    print('Completed all 21 fits',flush=True)
if __name__=='__main__':main()
