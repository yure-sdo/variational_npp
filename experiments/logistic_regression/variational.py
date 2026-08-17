import os
import sys
import torch
import pandas as pd

sys.path.append(os.path.abspath("src"))

from variational_npp import VariationalNPP
from sgld import SamplerSGLD

torch.manual_seed(0)

# load data
hist_data = pd.read_csv('data/logistic_regression/actg019.csv')
curr_data = pd.read_csv('data/logistic_regression/actg036.csv')

age_mean = hist_data['age'].mean()
age_std = hist_data['age'].std()

cd4_mean = hist_data['cd4'].mean()
cd4_std = hist_data['cd4'].std()

hist_data['age'] = (hist_data['age'] - age_mean) / age_std
curr_data['age'] = (curr_data['age'] - age_mean) / age_std
hist_data['cd4'] = (hist_data['cd4'] - cd4_mean) / cd4_std
curr_data['cd4'] = (curr_data['cd4'] - cd4_mean) / cd4_std

x_hist = torch.tensor(hist_data[['age', 'race', 'treatment', 'cd4']].values, dtype=torch.float32)
x_curr = torch.tensor(curr_data[['age', 'race', 'treatment', 'cd4']].values, dtype=torch.float32)
y_hist = torch.tensor(hist_data['outcome'].values, dtype=torch.float32)
y_curr = torch.tensor(curr_data['outcome'].values, dtype=torch.float32)

ones_hist = torch.ones((x_hist.shape[0], 1), dtype=torch.float32)
ones_curr = torch.ones((x_curr.shape[0], 1), dtype=torch.float32)

x_hist = torch.cat([ones_hist, x_hist], dim=1)
x_curr = torch.cat([ones_curr, x_curr], dim=1)


# define likelihood functions
def log_lik_hist(theta):
    logits = x_hist @ theta
    probs = torch.sigmoid(logits).clamp(1e-9, 1-1e-9)
    return (y_hist * torch.log(probs) + (1 - y_hist) * torch.log(1 - probs)).sum()


def log_lik_curr(theta):
    logits = x_curr @ theta
    probs = torch.sigmoid(logits).clamp(1e-9, 1-1e-9)
    return (y_curr * torch.log(probs) + (1 - y_curr) * torch.log(1 - probs)).sum()


def logreg_mle(X, y, lr=1e-2, max_iter=5000):
    n, d = X.shape
    theta = torch.zeros(d, requires_grad=True)

    optimizer = torch.optim.Adam([theta], lr=lr)

    for _ in range(max_iter):
        optimizer.zero_grad()
        logits = X @ theta
        probs = torch.sigmoid(logits).clamp(1e-9, 1-1e-9)
        loss = - (y * torch.log(probs) + (1 - y) * torch.log(1 - probs)).sum()
        loss.backward()
        optimizer.step()

    return theta.detach()


hist_mle = logreg_mle(x_hist, y_hist)
curr_mle = logreg_mle(x_curr, y_curr)

# define priors
prior_dist_theta = torch.distributions.MultivariateNormal(loc=torch.zeros(5), scale_tril=torch.diag(torch.tensor([5.0,1.0,1.0,1.0,1.0])))
prior_dist_eta = torch.distributions.Beta(1,1)

sgld = SamplerSGLD(
    log_lik_fn=log_lik_hist,
    prior_dist=prior_dist_theta,
    init_params=hist_mle,
    step_size=1e-2,
    n_iter_per_step=1,
    n_burnin_steps=1000,
)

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
    vi_model.mu[-1] = 10

q = vi_model.fit(
    num_iter=20000,
    return_elbo=False,
    optimizer_kwargs = {'lr': 1e-3}
)

print("\nmean:", q.loc.detach().numpy())
print("\ncov:", q.covariance_matrix.detach().numpy())

samples = q.rsample((40000,))
eta_samples = torch.sigmoid(samples[:, -1])
samples = torch.cat([samples[:, :-1], eta_samples.unsqueeze(1)], dim=1)

cols = ["(Intercept)", "age", "race", "treatment", "cd4", "eta"]

df_samples = pd.DataFrame(samples.detach().cpu().numpy(), columns=cols)

df_samples.to_parquet("data/logistic_regression/samples_variational.parquet", index=False)