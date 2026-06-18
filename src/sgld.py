import torch


class SamplerSGLD:
    """
    Stochastic Gradient Langevin Dynamics (SGLD) sampler.

    Maintains a single particle that is updated using noisy gradient steps
    targeting a tempered posterior of the form:

        log p(theta | eta) ∝ eta * log_lik_fn(theta) + log prior(theta)

    Optionally applies RMSprop preconditioning to rescale the gradient and
    noise in each dimension.

    During the burn-in phase (first n_burnin_steps iterations), no noise is
    injected and the particle follows a deterministic gradient ascent path.
    After burn-in, Langevin noise is added and the chain begins sampling.

    Args:
        log_lik_fn (callable): Function computing the log-likelihood of the
            data at theta. Must accept a 1D tensor and return a scalar.
        prior_dist (Distribution): Prior distribution over theta, must
            implement log_prob(theta).
        init_params (Tensor): Initial value of the particle theta.
        step_size (float, optional): SGLD step size (epsilon). Controls both
            the gradient step (0.5 * epsilon) and the noise scale
            (sqrt(epsilon)). Default: 1e-3.
        n_iter_per_step (int, optional): Number of SGLD updates performed per
            call to sample_step. Default: 5.
        n_burnin_steps (int, optional): Number of initial steps without noise
            injection. The burn-in is run automatically at construction time
            with eta=0 (prior only). Default: 0.
        use_preconditioner (bool, optional): Whether to apply RMSprop
            preconditioning. If True, each dimension is rescaled by
            1/sqrt(momentum + diagonal_bias), where momentum is an exponential
            moving average of squared gradients. Default: False.
        precondition_decay_rate (float, optional): Decay rate for the RMSprop
            momentum update. Only used when use_preconditioner=True.
            Default: 0.95.
        diagonal_bias (float, optional): Small constant added to the
            preconditioner denominator to prevent division by zero. Only used
            when use_preconditioner=True. Default: 1e-8.
    """

    def __init__(self,
                 log_lik_fn,
                 prior_dist,
                 init_params,
                 step_size=1e-3,
                 n_iter_per_step=5,
                 n_burnin_steps=0,
                 use_preconditioner=False,
                 precondition_decay_rate=0.95,
                 diagonal_bias=1e-8):

        self.log_lik_fn = log_lik_fn
        self.prior_dist = prior_dist
        self.step_size = step_size
        self.n_iter = n_iter_per_step
        self.n_burnin_steps = n_burnin_steps
        self.use_preconditioner = use_preconditioner
        self.precondition_decay_rate = precondition_decay_rate
        self.diagonal_bias = diagonal_bias
        self.particle = init_params.clone().detach()
        self.iteration = 0
        self.momentum = torch.ones_like(init_params)

        self.sample_step(eta=torch.tensor(0.0), steps=n_burnin_steps)

    def sample_step(self, eta, steps=None):
        """
        Perform one or more SGLD updates of the particle.

        Each update follows:

            theta <- theta + 0.5 * epsilon * G * grad_log_post
                           + sqrt(epsilon) * sqrt(G) * noise

        where G is the preconditioner (identity if use_preconditioner=False),
        epsilon is the step size, and noise ~ N(0, I). During burn-in
        (iteration <= n_burnin_steps) the noise term is suppressed.

        The method returns an estimate of the gradient of log c_0(eta) with
        respect to eta, computed as the log-likelihood evaluated at the
        updated particle. This is used by VariationalNPP to estimate the
        normalisation constant term in the ELBO.

        Args:
            eta (Tensor): Tempering parameter in [0, 1]. Controls the weight
                of the likelihood in the tempered posterior.
            steps (int, optional): Number of SGLD steps to perform. Defaults
                to n_iter_per_step.

        Returns:
            Tensor: log_lik_fn evaluated at the updated particle (scalar,
                detached from the computation graph).
        """
        steps = steps if steps is not None else self.n_iter
        eta = eta.detach()
        theta = self.particle.clone().requires_grad_(True)

        for _ in range(steps):
            log_post = eta * self.log_lik_fn(theta) + self.prior_dist.log_prob(theta)
            grad = torch.autograd.grad(log_post, theta)[0]

            with torch.no_grad():
                self.iteration += 1

                if self.use_preconditioner:
                    self.momentum.add_(
                        (1.0 - self.precondition_decay_rate) * (grad ** 2 - self.momentum)
                    )
                    preconditioner = 1.0 / torch.sqrt(self.momentum + self.diagonal_bias)
                else:
                    preconditioner = torch.ones_like(grad)

                if self.iteration > self.n_burnin_steps:
                    sigma = 1.0 / torch.sqrt(torch.tensor(self.step_size))
                else:
                    sigma = torch.zeros_like(theta)

                noise = torch.randn_like(theta)
                update = (
                    0.5 * preconditioner * grad +
                    noise * sigma * torch.sqrt(preconditioner)
                )
                theta = (theta + self.step_size * update).detach().requires_grad_(True)

        self.particle = theta.detach()
        return self.log_lik_fn(self.particle).detach()