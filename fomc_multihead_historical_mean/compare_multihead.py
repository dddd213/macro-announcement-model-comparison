"""Run next-day SPY forecasts with event graph attention and a causal mean feature.

Usage: python compare_multihead.py daily.csv decisions.csv baseline_folder output_folder
Requires NumPy and SciPy, plus compare.py and daily_predictions.csv from the original run.
"""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

HEADS = 10
SEED = 20261125
PRIOR_STRENGTH = 0.01

def load_baseline(folder):
    spec = importlib.util.spec_from_file_location("baseline", folder / "compare.py")
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    return module

def attend(scores, messages, mask, theta):
    # Each head has its own score vector and its own softmax over eligible meetings.
    logits = np.where(mask[:, :, None], scores @ theta.T, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    summaries = weights.transpose(0, 2, 1) @ messages
    return weights, summaries

def fit_multi(x, y, project, scores, messages, mask, initial, warm):
    n, _, k = scores.shape
    heads = len(initial)
    root_h = np.sqrt(heads)
    base = project @ y
    y_res = y - x @ base
    def evaluate(flat_theta, details=False):
        theta = flat_theta.reshape(heads, k)
        weights, summaries = attend(scores, messages, mask, theta)
        outputs = summaries.reshape(n, -1) / root_h
        center = outputs.mean(axis=0)
        z = outputs - center
        z_on_x = project @ z
        residual_z = z - x @ z_on_x
        gram = z.T @ residual_z / n
        gram.flat[::len(gram)+1] += PRIOR_STRENGTH
        value_coef = cho_solve(cho_factor(gram, check_finite=False), z.T @ y_res / n, check_finite=False)
        market_coef = base - z_on_x @ value_coef
        err = x @ market_coef + z @ value_coef - y
        loss = err@err/n + PRIOR_STRENGTH * (
            market_coef@market_coef + value_coef@value_coef + np.sum(theta**2)/heads)
        if details:
            return market_coef, value_coef, center, loss
        per_head = value_coef.reshape(heads, -1) / root_h
        message_values = messages @ per_head.T
        combined = (summaries * per_head).sum(axis=2)
        derivative = weights * (message_values - combined[:, None, :]) * err[:, None, None]
        gradient = (2/n) * (derivative.reshape(-1, heads).T @ scores.reshape(-1, k))
        gradient += (2*PRIOR_STRENGTH/heads) * theta
        return loss, gradient.ravel()
    def optimize(start):
        result = minimize(evaluate,start.ravel(),method='L-BFGS-B',jac=True,
                          options={'maxiter':150,'gtol':2e-6,'ftol':1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        return result
    result = optimize(initial)
    # A second candidate is considered only if the new fit worsens the warm-start
    # training objective; neither the choice nor stopping uses forecast outcomes.
    if warm is not None and evaluate(warm.ravel(),True)[-1] < result.fun-1e-9:
        alternate = optimize(warm)
        if alternate.fun < result.fun:
            result = alternate
    a,b,center,loss = evaluate(result.x,True)
    return result.x.reshape(heads,k),a,b,center,result.nit,loss

def historical_mean(prices):
    returns = 100*np.log(prices[1:]/prices[:-1])
    return np.r_[np.nan,np.cumsum(returns)/np.arange(1,len(prices))]

def main():
    daily_path, decisions_path, baseline_dir, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True,parents=True)
    base = load_baseline(baseline_dir)
    dates,origins,y,market,msg,scores,mask,events = base.build(daily_path,decisions_path)
    daily = base.read_csv(daily_path)
    price_col = list(daily[0])[1]
    price = np.array([float(r[price_col]) for r in daily])
    mean = historical_mean(price)[origins]
    assert np.isfinite(mean).all()
    first = np.searchsorted(dates[origins+1],base.FIRST_TEST)
    predictions_path = baseline_dir / 'daily_predictions.csv'
    archived_path = baseline_dir / '일별_예측.csv'
    if not predictions_path.is_file() and archived_path.is_file():
        predictions_path = archived_path
    records = base.read_csv(predictions_path)
    assert len(records)==len(y)-first
    assert all(r['origin']==dates[t] and r['target']==dates[t+1] for r,t in zip(records,origins[first:]))
    assert np.allclose(y[first:],[float(r['actual_return_pct']) for r in records],atol=1e-12,rtol=0)
    models = ('past_mean_daily','graph_one_mean','graph_ten','graph_ten_mean')
    pred = {key:np.full(len(y),np.nan) for key in models}
    pred['past_mean_daily'] = mean.copy()
    rng = np.random.default_rng(SEED)
    warm = {False:None,True:None}
    one = np.zeros(scores.shape[-1])
    diagnostics = []
    spread = np.zeros(len(y))
    head_stats = []
    for fold, start in enumerate(range(first,len(y),base.REFIT), 1):
        stop = min(start+base.REFIT,len(y))
        a,b = slice(None,start),slice(start,stop)
        assert dates[origins[start-1]+1] == dates[origins[start]]
        ybar = y[a].mean()
        center_y = y[a]-ybar
        # Use the same perturbation for the two ablation fits in every block.
        noise = rng.normal(size=(HEADS,scores.shape[-1]))/np.sqrt(scores.shape[-1])
        for use_mean, key in [(False,'graph_ten'),(True,'graph_ten_mean')]:
            raw = np.column_stack((market,mean)) if use_mean else market
            x,xt = base.standardize(raw[a],raw[b])
            project = base.solver(x)
            if use_mean:
                offset,one = base.graph(x,xt,project,center_y,scores[a],msg[a],mask[a],
                                        scores[b],msg[b],mask[b],one)
                pred['graph_one_mean'][b]=ybar+offset
            prior = warm[use_mean]
            initial = noise if prior is None else prior + 0.25*noise
            theta,cm,ce,cz,nit,loss = fit_multi(x,center_y,project,scores[a],msg[a],mask[a],
                                               initial,prior)
            warm[use_mean]=theta
            w,z = attend(scores[b],msg[b],mask[b],theta)
            assert np.isfinite(w).all() and np.allclose(w.sum(axis=1),1)
            assert np.all(w[~mask[b]]==0)
            pred[key][b] = ybar + xt@cm + (z.reshape(stop-start,-1)/np.sqrt(HEADS)-cz)@ce
            # Pairwise total variation distance between heads' event distributions.
            distance = np.mean([np.abs(w[:,:,i]-w[:,:,j]).sum(axis=1)/2
                                for i,j in itertools.combinations(range(HEADS),2)],axis=0)
            diagnostics.append(dict(fold=fold,model=key,first_target=dates[origins[start]+1],
                last_target=dates[origins[stop-1]+1],train_examples=start,iterations=nit,
                train_loss=loss,mean_pairwise_attention_distance=distance.mean()))
            if use_mean:
                spread[b]=distance
                for h in range(HEADS):
                    means = w[:,:,h].mean(axis=0)
                    head_stats.append(dict(fold=fold,head=h+1,days=stop-start,
                        first_target=dates[origins[start]+1],last_target=dates[origins[stop-1]+1],
                        latest_event=means[0],second_event=means[1],third_event=means[2],fourth_event=means[3]))
        if fold==1 or fold%6==0:
            print(f'Completed fold {fold} through {dates[origins[stop-1]+1]}',flush=True)
    for key in models:
        assert np.isfinite(pred[key][first:]).all()
    for i,r in enumerate(records,first):
        for key in models:r[key]=pred[key][i]
        r['mean_attention_head_distance']=spread[i]
    base.write(out/'daily_predictions.csv',records)
    base.write(out/'meeting_attention_by_head.csv',head_stats)
    base.write(out/'training_diagnostics.csv',diagnostics)
    target = y[first:]
    event = events[origins[first:]]
    all_keys = ['past_mean_daily','expanding_mean','ols_spy_20days','ridge_market','ridge_with_bp',
                'ols_with_bp','graph_bp','graph_one_mean','graph_ten','graph_ten_mean']
    squared = {}
    metrics=[]
    for key in all_keys:
        err = np.array([float(r[key]) for r in records])-target
        squared[key] = err**2
        for scope,sub in [('all',np.ones(len(records),bool)),('fomc_next_close',event)]:
            metrics.append(dict(scope=scope,model=key,n=sub.sum(),mse_pct_squared=squared[key][sub].mean(),
                                mae_pct=np.abs(err[sub]).mean()))
    base.write(out/'out_of_sample_errors.csv',metrics)
    rng = np.random.default_rng(2026)
    length=base.REFIT
    starts=rng.integers(0,len(records)-length+1,(3000,int(np.ceil(len(records)/length))))
    idx=(starts[:,:,None]+np.arange(length)).reshape(len(starts),-1)[:,:len(records)]
    intervals=[]
    for key in all_keys[:-1]:
        diff=squared['graph_ten_mean']-squared[key]
        limits=np.quantile(diff[idx].mean(axis=1),[.025,.975])
        intervals.append(dict(model='graph_ten_mean',comparison=key,mean_mse_difference=diff.mean(),
                              interval_low=limits[0],interval_high=limits[1]))
    base.write(out/'model_error_differences.csv',intervals)
    print('Finished',len(records),'forecasts and',event.sum(),'announcement origins',flush=True)

if __name__=='__main__':
    main()
