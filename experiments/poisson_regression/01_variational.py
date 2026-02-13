import os
import sys
import torch
import pandas as pd

sys.path.append(os.path.abspath("src"))

from variational_npp import VariationalNPP
from sgld import SamplerSGLD

torch.manual_seed(0)

hist_pseudo = pd.read_csv('data/poisson_regression/E1684_pseudo.csv')
curr_pseudo = pd.read_csv('data/poisson_regression/E1690_pseudo.csv')

def build_design_matrix(df, device=None, dtype=torch.float32):
    interval_dummies = pd.get_dummies(df['interval'], prefix='interval', drop_first=True)
    covariates = df[['treatment', 'sex', 'cage', 'node_bin']].reset_index(drop=True)
    X = pd.concat([pd.Series(1.0, index=df.index, name='(Intercept)'),
                   interval_dummies,
                   covariates], axis=1).astype(float)
    X_tensor = torch.tensor(X.values, dtype=dtype, device=device)
    return X_tensor

with torch.no_grad():
    X_hist = build_design_matrix(hist_pseudo)
    log_exposure_hist = torch.tensor(hist_pseudo['log_exposure'].values)
    Y_hist = torch.tensor(hist_pseudo['failcens'].values)
    X_curr = build_design_matrix(curr_pseudo)
    log_exposure_curr = torch.tensor(curr_pseudo['log_exposure'].values)
    Y_curr = torch.tensor(curr_pseudo['failcens'].values)


def log_lik_hist(theta):
    if theta.ndim == 1:
        theta = theta.unsqueeze(0)
    eta = theta @ X_hist.T + log_exposure_hist
    mu = torch.exp(eta)
    loglik = torch.sum(Y_hist * eta - mu, dim=1)
    return loglik


def log_lik_curr(theta):
    if theta.ndim == 1:
        theta = theta.unsqueeze(0)
    eta = theta @ X_curr.T + log_exposure_curr
    mu = torch.exp(eta)
    loglik = torch.sum(Y_curr * eta - mu, dim=1)
    return loglik


def poisson_mle(X, y, log_exposure, max_iter=500, tol=1e-6):
    n, p = X.shape
    beta = torch.zeros(p, requires_grad=True)

    optimizer = torch.optim.LBFGS(
        [beta],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=tol,
        tolerance_change=tol,
        line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        eta = X @ beta + log_exposure
        mu = torch.exp(eta)
        neg_loglik = -torch.sum(y * eta - mu)
        neg_loglik.backward()
        return neg_loglik

    optimizer.step(closure)

    return beta.detach()

with torch.no_grad():
    hist_mle = poisson_mle(X_hist, Y_hist, log_exposure_hist)
    curr_mle = poisson_mle(X_curr, Y_curr, log_exposure_curr)

prior_dist_theta = torch.distributions.MultivariateNormal(loc=torch.zeros(9), scale_tril=10.0*torch.eye(9))
prior_dist_eta = torch.distributions.Beta(1,1)

sgld = SamplerSGLD(
    log_lik_fn=log_lik_hist,
    prior_dist=prior_dist_theta,
    init_params=hist_mle,
    step_size=1e-8,
    n_iter_per_step=1
)

sgld.warmup(steps=1000)

vi_model = VariationalNPP(
    dim_theta=len(hist_mle),
    log_lik_curr=log_lik_curr,
    log_lik_hist=log_lik_hist,
    prior_theta=prior_dist_theta,
    prior_eta=prior_dist_eta,
    sgld_sampler=sgld
)

with torch.no_grad():
    vi_model.mu[:-1] = hist_mle
    vi_model.mu[-1] = -5
    vi_model.L_raw[-1,-1] = -10

q = vi_model.fit(
    num_iter=30000,
    max_grad_norm=10.0,
    optimizer_cls=torch.optim.SGD,
    optimizer_kwargs={'lr': 1e-3}
)

print("\nmean:", q.loc.detach().numpy())
print("\ncov:", q.covariance_matrix.detach().numpy())

samples = q.rsample((40000,))
eta_samples = torch.sigmoid(samples[:, -1])
samples = torch.cat([samples[:, :-1], eta_samples.unsqueeze(1)], dim=1)

cols = ["(Intercept)", "interval(0.26, 0.54]", "interval(0.54, 0.89]", "interval(0.89, 1.63]",
        "interval(1.63, inf]", "treatment", "sex", "cage", "node_bin", "eta"]

df_samples = pd.DataFrame(samples.detach().cpu().numpy(), columns=cols)

df_samples.to_parquet("data/poisson_regression/samples_variational.parquet", index=False)