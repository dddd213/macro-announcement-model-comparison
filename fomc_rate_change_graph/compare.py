"""Expanding, next-session SPY return forecasts with a single event-attention head.
Usage: python compare.py daily.csv decisions.csv output_directory
Dependencies: Python, NumPy, SciPy. Target and errors use percentage points.
"""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

PENALTY = 0.01
N_EVENTS = 4
REFIT = 40
FIRST_TEST = '2021-01-01'
MODELS = ('expanding_mean','ols_with_bp','ridge_market','ridge_with_bp','graph_dates','graph_bp','ols_spy_20days')

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def build(daily_path, decisions_path):
    rows = read_csv(daily_path)
    names = list(rows[0])
    assert len(names) == 60
    dates = np.array([r[names[0]] for r in rows])
    assert all(dates[1:] > dates[:-1])
    x = np.array([[float(r[n]) for n in names[1:]] for r in rows])
    prices = x[:, 0].copy()
    x[:, 0] = np.log(prices)
    vix = x[:, 1]
    event = x[:, 2] == 1
    event_idx = np.flatnonzero(event)
    daily_return = x[:, names.index('spy_logret_1d') - 1] * 100
    decisions = {r['event_date']: float(r['target_midpoint_change_bp']) for r in read_csv(decisions_path)}
    assert set(dates[event_idx]).issubset(decisions) and np.isfinite(x).all()
    # Every feature for origin t is known by its close. The target is the next close.
    origins = np.arange(39, len(x) - 1)
    market = np.stack([np.r_[x[i], x[i-39:i+1].mean(axis=0)] for i in origins])
    message = np.zeros((len(origins), N_EVENTS, 10))
    score = np.zeros((len(origins), N_EVENTS, 5))
    valid = np.zeros((len(origins), N_EVENTS), dtype=bool)
    for row, t in enumerate(origins):
        eligible = event_idx[event_idx <= t][-N_EVENTS:][::-1]
        for k, j in enumerate(eligible):
            age = t - j
            change = decisions[dates[j]] / 25.0
            lag = np.log1p(age) / 4
            is_today = float(age == 0)
            vix_gap = abs(vix[t] - vix[j]) / 10
            # Both ablations get the same dates, market context, and lags.
            message[row, k] = [1, lag, is_today, (vix[j]-20)/10, daily_return[j],
                               vix_gap, change, abs(change), is_today*change, is_today*abs(change)]
            score[row, k] = [lag, is_today, vix_gap, change, abs(change)]
            valid[row, k] = True
    assert valid.any(axis=1).all()
    y = 100 * np.log(prices[origins+1] / prices[origins])
    return dates, origins, y, market, message, score, valid, event

def solver(a):
    n = len(a)
    return cho_solve(cho_factor(a.T @ a / n + PENALTY*np.eye(a.shape[1]), check_finite=False),
                     a.T / n, check_finite=False)

def standardize(train, test):
    center, scale = train.mean(axis=0), train.std(axis=0)
    keep = scale > 1e-8
    return (train[:, keep]-center[keep])/scale[keep], (test[:, keep]-center[keep])/scale[keep]

def attention(s, m, valid, theta):
    logits = np.where(valid, s @ theta, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights, np.einsum('ne,nem->nm', weights, m)

def graph(x, x_test, project, y, s, m, v, s_test, m_test, v_test, init):
    n = len(y)
    base_coef = project @ y
    y_res = y - x @ base_coef
    def fit(theta, detail=False):
        weights, z = attention(s,m,v,theta)
        zm = z.mean(axis=0)
        z = z - zm
        z_on_x = project @ z
        z_res = z - x @ z_on_x
        gram = z.T @ z_res/n + PENALTY*np.eye(z.shape[1])
        b = np.linalg.solve(gram, z.T @ y_res/n)
        a = base_coef - z_on_x @ b
        err = x @ a + z @ b - y
        if detail:
            return a,b,zm
        loss = err@err/n + PENALTY*(a@a + b@b + theta@theta)
        # Envelope theorem: a and b minimize the conditional ridge objective.
        msg = m @ b
        centered = msg - (z+zm) @ b[:,None]
        grad = (2/n)*np.einsum('n,ne,nek->k',err,weights*centered,s) + 2*PENALTY*theta
        return loss,grad
    result = minimize(fit, init, method='L-BFGS-B', jac=True, options={'maxiter':60,'ftol':1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    a,b,zm = fit(result.x, True)
    _,zt = attention(s_test,m_test,v_test,result.x)
    return x_test@a + (zt-zm)@b, result.x

def write(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    dates, origins, y, market, m, s, valid, events = build(sys.argv[1], sys.argv[2])
    out = Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
    target_dates = dates[origins+1]
    cut = np.searchsorted(target_dates, FIRST_TEST)
    prices = np.array([float(list(r.values())[1]) for r in read_csv(sys.argv[1])])
    spy_ret = np.r_[np.nan, 100*np.diff(np.log(prices))]
    lag20 = np.stack([spy_ret[i-19:i+1] for i in origins])
    pred = np.full((len(y),len(MODELS)), np.nan)
    theta = {False:np.zeros(3),True:np.zeros(5)}
    for start in range(cut,len(y),REFIT):
        a,b = slice(None,start),slice(start,min(start+REFIT,len(y)))
        assert target_dates[start-1] <= dates[origins[start]]
        mx,mt = standardize(market[a],market[b])
        center = y[a].mean()
        yc = y[a] - center
        project = solver(mx)
        linear = np.c_[market, m.reshape(len(m),-1)]
        lx,lt=standardize(linear[a],linear[b])
        ols=np.linalg.lstsq(lx,yc,rcond=1e-7)[0]
        lx20,lt20 = standardize(lag20[a],lag20[b])
        pred[b,6] = center+lt20@np.linalg.lstsq(lx20,yc,rcond=1e-7)[0]
        pred[b,0] = center
        pred[b,1] = center+lt@ols
        pred[b,2] = center+mt@(project@yc)
        pred[b,3] = center+lt@(solver(lx)@yc)
        for with_bp, col in [(False,4),(True,5)]:
            sc=s if with_bp else s[:,:,:3]
            msg=m if with_bp else m[:,:,:6]
            fut,theta[with_bp]=graph(mx,mt,project,yc,sc[a],msg[a],valid[a],sc[b],msg[b],valid[b],theta[with_bp])
            pred[b,col] = center+fut
    y=y[cut:];pred=pred[cut:];origins=origins[cut:];target_dates=target_dates[cut:]
    assert np.isfinite(pred).all()
    rows=[{'origin':dates[t],'target':target_dates[i],'fomc_at_origin':int(events[t]),
           'actual_return_pct':y[i],**dict(zip(MODELS,pred[i]))} for i,t in enumerate(origins)]
    write(out/'daily_predictions.csv',rows)
    stats=[]
    for scope,idx in [('all',np.ones(len(y),bool)),('close_after_announcement_to_next_close',events[origins])]:
        for j,model in enumerate(MODELS):
            err=pred[idx,j]-y[idx]
            stats.append({'scope':scope,'model':model,'n':len(err),'mse_pct_squared':np.mean(err**2),'mae_pct':np.abs(err).mean()})
    write(out/'out_of_sample_errors.csv',stats)
    for row in stats:print(row)
    # Paired, moving-block bootstrap over the chronological series; 40-session blocks.
    rng=np.random.default_rng(2026); n=len(y)
    starts=rng.integers(0,n-REFIT+1,(3000,int(np.ceil(n/REFIT))))
    idx=(starts[:,:,None]+np.arange(REFIT)).reshape(len(starts),-1)[:,:n]
    pairs=[]
    for col in [0,1,2,3,4,6]:
        diff=(pred[:,5]-y)**2-(pred[:,col]-y)**2
        lo,hi=np.quantile(diff[idx].mean(axis=1),[.025,.975])
        pairs.append({'graph_minus':MODELS[col],'mean_difference':diff.mean(),'interval_low':lo,'interval_high':hi})
    write(out/'model_error_differences.csv',pairs)
    print(pairs)

if __name__=='__main__':main()
