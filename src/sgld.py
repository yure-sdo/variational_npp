import math
import torch

class SamplerSGLD:
    """
    Stochastic Gradient Langevin Dynamics (SGLD) sampler.

    Maintains a single particle that is updated using noisy gradient steps
    targeting a tempered posterior of the form:
        log p(theta | eta) ∝ eta * log_lik_fn(theta) + log prior(theta)

    Args:
        log_lik_fn (callable): Function computing log-likelihood at theta.
        prior_dist (Distribution): Prior distribution over theta.
        init_params (Tensor): Initial value of theta.
        step_size (float): SGLD step size.
        n_iter_per_step (int): Number of SGLD updates per call.
    """
    def __init__(self, log_lik_fn, prior_dist, init_params, step_size=1e-3, n_iter_per_step=5):
        self.log_lik_fn = log_lik_fn
        self.prior_dist = prior_dist
        self.step_size = step_size
        self.n_iter = n_iter_per_step
        self.particle = init_params.clone().detach()

    def warmup(self, steps=200):
        """
        Run several SGLD steps to move the particle toward a high-density region.

        Args:
            steps (int): Number of warmup iterations.
        """
        self.sample_step(eta=torch.tensor(0.0), steps=steps)

    def sample_step(self, eta, steps=None):
        """
        Perform SGLD updates.

        Args:
            eta (Tensor or float): Tempering parameter in [0, 1].
            steps (int, optional): Number of SGLD steps. Defaults to n_iter.

        Returns:
            Tensor: log_lik_fn evaluated at the updated particle (detached).
        """
        steps = steps if steps is not None else self.n_iter
        eta = eta.detach()
        theta = self.particle.clone().requires_grad_(True)

        for _ in range(steps):
            log_post = eta * self.log_lik_fn(theta) + self.prior_dist.log_prob(theta)

            grad = torch.autograd.grad(log_post, theta)[0]
            torch.nn.utils.clip_grad_norm_([grad], 1.0)

            with torch.no_grad():
                noise = math.sqrt(self.step_size) * torch.randn_like(theta, device=theta.device)
                theta = (theta + 0.5 * self.step_size * grad + noise).detach().requires_grad_(True)

        self.particle = theta.detach()

        return self.log_lik_fn(self.particle).detach()