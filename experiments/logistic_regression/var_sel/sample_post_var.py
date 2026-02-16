import os
import sys
import math
import torch
import pandas as pd
import time
from lognc import lognc_laplace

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


# map_models = {"M1": ["age", "treatment", "cd4"], #M5
#                 "M2": ["age", "treatment", "race", "cd4"], #M8
#                 "M3": ["treatment", "cd4"], #M2
#                 "M4": ["treatment", "race", "cd4"], #M6
#                 "M5": ["age", "cd4"], #M4
#                 "M6": ["age", "race", "cd4"], #M7
#                 "M7": ["cd4"], #M1
#                 "M8": ["race", "cd4"], #M3
#                 "M9": ["age", "treatment"], #M10
#                 "M10": ["age", "treatment", "race"], #M14
#                 "M11": ["treatment"], #M9
#                 "M12": ["treatment", "race"], #M13
#                 "M13": ["age"], #M11
#                 "M14": ["age", "race"], #M15
#                 "M15": ["race"]} #M12

map_models = {"M1": ["cd4"], 
                "M2": ["treatment", "cd4"],
                "M3": ["race", "cd4"],
                "M4": ["age", "cd4"], 
                "M5": ["age", "treatment", "cd4"], 
                "M6": ["treatment", "race", "cd4"], 
                "M7": ["age", "race", "cd4"], 
                "M8": ["age", "treatment", "race", "cd4"], 
                "M9": ["treatment"], 
                "M10": ["age", "treatment"], 
                "M11": ["age"], 
                "M12": ["race"], 
                "M13": ["treatment", "race"], 
                "M14": ["age", "treatment", "race"], 
                "M15": ["age", "race"]} 

elbo_models = {}

torch.cuda.synchronize()
start = time.perf_counter()
for model_name, covariates in map_models.items():
    x_hist = torch.tensor(hist_data[covariates].values, dtype=torch.float32)
    x_curr = torch.tensor(curr_data[covariates].values, dtype=torch.float32)
    y_hist = torch.tensor(hist_data['outcome'].values, dtype=torch.float32)
    y_curr = torch.tensor(curr_data['outcome'].values, dtype=torch.float32)
    ones_hist = torch.ones((x_hist.shape[0], 1), dtype=torch.float32)
    ones_curr = torch.ones((x_curr.shape[0], 1), dtype=torch.float32)
    x_hist = torch.cat([ones_hist, x_hist], dim=1)
    x_curr = torch.cat([ones_curr, x_curr], dim=1)
    p = x_hist.shape[1]

    hist_mle = logreg_mle(x_hist, y_hist)
    curr_mle = logreg_mle(x_curr, y_curr)

    # define likelihood functions
    def log_lik_hist(theta):
        logits = x_hist @ theta
        probs = torch.sigmoid(logits).clamp(1e-9, 1-1e-9)
        return (y_hist * torch.log(probs) + (1 - y_hist) * torch.log(1 - probs)).sum()


    def log_lik_curr(theta):
        logits = x_curr @ theta
        probs = torch.sigmoid(logits).clamp(1e-9, 1-1e-9)
        return (y_curr * torch.log(probs) + (1 - y_curr) * torch.log(1 - probs)).sum()

    # define priors
    prior_dist_theta = torch.distributions.MultivariateNormal(loc=torch.zeros(p), scale_tril=10.0*torch.eye(p))
    prior_dist_eta = torch.distributions.Beta(1,1)

    sgld = SamplerSGLD(
        log_lik_fn=log_lik_hist,
        prior_dist=prior_dist_theta,
        init_params=hist_mle,
        step_size=5e-3,
        n_iter_per_step=10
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

    q, elbo = vi_model.fit(
        num_iter=20000,
        max_grad_norm=torch.inf,
        optimizer_cls = torch.optim.SGD,
        optimizer_kwargs = {'lr': 1e-3}
    )
    logc0 = lognc_laplace(1, log_lik_hist, prior_dist_theta)
    elbo_models[model_name] = [elbo, logc0]

    samples = q.rsample((10000,))

    cols = ["(Intercept)"] + covariates + ["logit_a0s[1]"]
    df_samples = pd.DataFrame(samples.detach().cpu().numpy(), columns=cols)
    file_name_samples = f"data/logistic_regression/var_sel/samples_variational_{model_name}.feather"
    df_samples.to_feather(file_name_samples)


df_elbo = pd.DataFrame.from_dict(
    elbo_models,
    orient="index",
    columns=["elbo", "logc0"]
).reset_index()
df_elbo = df_elbo.rename(columns={"index": "model"})
df_elbo.loc[:, "elbo"] = df_elbo["elbo"].astype(float)
file_name_elbo = f"data/logistic_regression/var_sel/elbo_models.feather"
df_elbo.to_feather(file_name_elbo)
torch.cuda.synchronize()
end = time.perf_counter()
print(f"Total execution time: {end - start:.2f} seconds")


