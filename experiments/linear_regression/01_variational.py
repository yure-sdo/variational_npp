import os
import sys
import time
import torch
import pyarrow
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath("src"))

from variational_npp import VariationalNPP
from sgld import SamplerSGLD
from normal_invgamma import NormalInvGamma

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

df_all = pd.read_parquet("data/linear_regression/all_data.parquet")

torch.manual_seed(0)

results = []

for dim in range(10,101,10):
    df_curr = df_all[(df_all['dim'] == dim) & (df_all['dataset'] == 'current')]
    df_hist = df_all[(df_all['dim'] == dim) & (df_all['dataset'] == 'historical')]

    feature_cols = [f'x_{i}' for i in range(dim)]

    ones = torch.ones(10*dim, 1)

    X_curr = torch.tensor(df_curr[feature_cols].values, dtype=torch.float32)
    X_curr = torch.cat([torch.ones(X_curr.shape[0], 1), X_curr], dim=1)

    X_hist = torch.tensor(df_hist[feature_cols].values, dtype=torch.float32)
    X_hist = torch.cat([torch.ones(X_hist.shape[0], 1), X_hist], dim=1)
    
    y_curr = torch.tensor(df_curr['y'].values, dtype=torch.float32)
    y_hist = torch.tensor(df_hist['y'].values, dtype=torch.float32)

    log_lik_curr = make_loglik(X_curr, y_curr)
    log_lik_hist = make_loglik(X_hist, y_hist)

    mu0 = torch.zeros(dim+1)
    V0 = 100.0 * torch.eye(dim+1)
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
        n_iter_per_step=1,
        n_burnin_steps=200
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
        model.mu[-2] = -1.0
        model.mu[-1] = 0.0

    def lr(iter):
        if iter < dim*500 + 5000:
            return 1
        else:
            return (10000+dim*500 - iter)/5000

    start = time.time()

    q_dist = model.fit(
        num_iter=10000+dim*500,
        max_grad_norm=1.0,
        return_elbo=False,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={'lr': 1e-3},
        scheduler_cls=torch.optim.lr_scheduler.LambdaLR,
        scheduler_kwargs={'lr_lambda': lr}
    )

    end = time.time()

    elapsed = end - start

    # marginal distribution on the coefficients
    q_mean = q_dist.loc.detach().numpy()[:-2]

    print(q_mean[0])

    q_cov = q_dist.covariance_matrix.detach().numpy()[:-2,:-2]

    theta_samples = q_dist.rsample((40000,))
    beta_samples = theta_samples[:, :dim+1]
    log_sigma_samples = theta_samples[:, dim+1]
    log_sigma_samples = torch.clamp(log_sigma_samples, min=-20.0, max=20.0)
    sigma_samples = torch.exp(log_sigma_samples)
    
    # predictive at (1,...,1)
    mean_pred = beta_samples.sum(dim=1)
    y_samples = mean_pred + sigma_samples * torch.randn_like(sigma_samples)

    results.append({
        "dim": dim,
        "time_seconds": elapsed,
        "mean": q_mean.tolist(),
        "cov": q_cov.tolist(),
        "y_samples": y_samples.detach().numpy().tolist()
    })

    print(f"Total time for dim {dim}: {elapsed:.2f} seconds")

data_dict = {
    "dim": [r["dim"] for r in results],
    "time_seconds": [r["time_seconds"] for r in results],
    "mean": [r["mean"] for r in results], 
    "cov": [np.array(r["cov"]).flatten().tolist() for r in results],
    "y_samples": [r["y_samples"] for r in results] 
}

schema = pyarrow.schema([
    ('dim', pyarrow.int32()),
    ('time_seconds', pyarrow.float64()),
    ('mean', pyarrow.list_(pyarrow.float64())),
    ('cov', pyarrow.list_(pyarrow.float64())),
    ('y_samples', pyarrow.list_(pyarrow.float64()))
])

table = pyarrow.Table.from_pydict(data_dict, schema=schema)
pyarrow.parquet.write_table(table, "data/linear_regression/results_variational.parquet")
