import os
import sys
import torch
import pyarrow
import numpy as np
import pandas as pd
import concurrent.futures

sys.path.append(os.path.abspath("src"))

from variational_npp import VariationalNPP
from sgld import SamplerSGLD
from normal_invgamma import NormalInvGamma

torch.manual_seed(0)

def make_loglik(X, y):
    n, d = X.shape
    def log_lik(theta):
        beta = theta[..., :d]
        log_sigma = theta[..., d]
        sigma = torch.exp(log_sigma)

        y_pred = beta @ X.T
        resid = y.unsqueeze(0) - y_pred
        resid2 = (resid ** 2).sum(dim=-1)
        ll = -0.5 * resid2 / (sigma**2) - 0.5 * n * torch.log(2 * torch.pi * (sigma**2))
        return ll
    return log_lik


def process_replicate(rep, df_curr, df_hist):
    torch.set_num_threads(1)

    feature_cols = [f'X{i}' for i in range(1,50)]

    X_curr = torch.tensor(df_curr[feature_cols].values, dtype=torch.float32)
    X_curr = torch.cat([torch.ones(X_curr.shape[0], 1), X_curr], dim=1)

    X_hist = torch.tensor(df_hist[feature_cols].values, dtype=torch.float32)
    X_hist = torch.cat([torch.ones(X_hist.shape[0], 1), X_hist], dim=1)
    
    y_curr = torch.tensor(df_curr['y'].values, dtype=torch.float32)
    y_hist = torch.tensor(df_hist['y'].values, dtype=torch.float32)

    log_lik_curr = make_loglik(X_curr, y_curr)
    log_lik_hist = make_loglik(X_hist, y_hist)

    mu0 = torch.zeros(50)
    V0 = 100.0 * torch.eye(50)
    a, b = 2.1, 1.1

    prior_dist_theta = NormalInvGamma(mu0, V0, a, b)
    prior_dist_eta = torch.distributions.Beta(1, 1)

    beta_mle = torch.linalg.solve(X_hist.T @ X_hist, X_hist.T @ y_hist)
    residuals = y_hist - X_hist @ beta_mle
    sigma2_mle = torch.mean(residuals**2)
    log_sigma_mle = 0.5 * torch.log(sigma2_mle)

    hist_mle = torch.cat([beta_mle, log_sigma_mle.unsqueeze(0)])

    sgld = SamplerSGLD(
        log_lik_fn=log_lik_hist,
        prior_dist=prior_dist_theta,
        init_params=hist_mle,
        step_size=1e-4,
        n_iter_per_step=5,
        n_burnin_steps=200,
        use_preconditioner=True
    )

    model = VariationalNPP(
        dim_theta=len(hist_mle),
        log_lik_curr=log_lik_curr,
        log_lik_hist=log_lik_hist,
        prior_theta=prior_dist_theta,
        prior_eta=prior_dist_eta,
        sgld_sampler=sgld
    )

    with torch.no_grad():
        model.mu[:-2] = beta_mle
        model.mu[-2] = 0.0
        model.mu[-1] = 0.0

    def lr(iter):
        return 1 if iter < 30000 else (35000 - iter)/5000

    q_dist = model.fit(
        num_iter=35000,
        return_elbo=False,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={'lr': 1e-3},
        scheduler_cls=torch.optim.lr_scheduler.LambdaLR,
        scheduler_kwargs={'lr_lambda': lr}
    )

    mean = q_dist.mean.detach().cpu().numpy()
    cov = q_dist.covariance_matrix.detach().cpu().numpy()
    
    return {
        'replicate': rep,
        'mean': mean.tolist(),
        'cov': cov.tolist()
    }

if __name__ == '__main__':
    max_workers = os.cpu_count() - 1
    print(f"Starting parallel processing using {max_workers} workers...")

    data = pd.read_parquet("data/linear_regression/sim_study/sim_data.parquet")

    tasks = []
    for rep in range(1,201):
        df_curr = data[(data['replicate'] == rep) & (data['data_id'] == 'current')]
        df_hist = data[(data['replicate'] == rep) & data['data_id'].isin(['hist1', 'hist2'])]
        tasks.append((rep, df_curr, df_hist))

    results = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_replicate, *task): task[0] for task in tasks}
        
        for future in concurrent.futures.as_completed(futures):
            rep_num = futures[future]
            try:
                res = future.result()
                results.append(res)
                print(f"Finished replicate {rep_num} / 200")
            except Exception as exc:
                print(f"Replicate {rep_num} generated an exception: {exc}")

    df_results = pd.DataFrame(results).sort_values('replicate').reset_index(drop=True)
    
    os.makedirs("data/linear_regression/sim_study", exist_ok=True)
    df_results.to_parquet("data/linear_regression/sim_study/variational_results.parquet", engine="pyarrow")
