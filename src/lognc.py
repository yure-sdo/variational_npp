import math
import torch
import numpy as np
from scipy.interpolate import interp1d


def lognc_laplace(eta, log_lik_hist, prior_dist_theta, max_iter=500, lr=1e-2):
    dim = int(torch.tensor(prior_dist_theta.event_shape).prod())

    theta = torch.zeros(dim, requires_grad=True)

    optimizer = torch.optim.LBFGS(
        [theta],
        max_iter=max_iter,
        lr=lr,
        line_search_fn="strong_wolfe"
    )

    def log_post(t):
        return (
            prior_dist_theta.log_prob(t)
            + eta * log_lik_hist(t)
        )

    def closure():
        optimizer.zero_grad()
        loss = -log_post(theta)
        loss.backward()
        return loss

    optimizer.step(closure)

    theta_map = theta.detach()

    theta_map = theta_map.requires_grad_(True)

    H = -torch.autograd.functional.hessian(log_post, theta_map)
    sign, logdet = torch.linalg.slogdet(H)

    lognc = (
        log_post(theta_map)
        + 0.5 * dim * math.log(2 * math.pi)
        - 0.5 * logdet
    )

    return lognc.item()


def lognc_fn(n_points, log_lik_hist, prior_dist_theta):
    etas = np.linspace(0, 1, n_points)

    logncs = []
    theta_prev = None

    for i, eta in enumerate(etas):
        lognc = lognc_laplace(eta, log_lik_hist, prior_dist_theta)
        logncs.append(lognc)

    logncs = np.asarray(logncs)

    interp = interp1d(etas, logncs, kind="cubic", fill_value="extrapolate")

    return interp