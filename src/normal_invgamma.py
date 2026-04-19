import math
import torch

class NormalInvGamma(torch.nn.Module):
    """
    Normal-Inverse-Gamma distribution over (beta, log_sigma).

    This class represents a joint distribution where:
        sigma^2 ~ Inverse-Gamma(a, b)
        beta | sigma^2 ~ Normal(mu0, sigma^2 * V0)

    The parameterization uses log(sigma) instead of sigma^2 directly for
    improved numerical stability and unconstrained optimization.

    The full parameter vector is:
        theta = [beta (d,), log_sigma (1,)]

    Args:
        mu0 (Tensor): Prior mean of beta, shape (d,).
        V0 (Tensor): Prior covariance scaling matrix, shape (d, d).
        a (float): Shape parameter of the Inverse-Gamma distribution.
        b (float): Rate parameter of the Inverse-Gamma distribution.
    """
    def __init__(self, mu0, V0, a, b):
        super().__init__()
        self.register_buffer('mu0', mu0)
        self.register_buffer('a', torch.tensor(a, dtype=mu0.dtype, device=mu0.device))
        self.register_buffer('b', torch.tensor(b, dtype=mu0.dtype, device=mu0.device))
        self.d = mu0.numel()

        L = torch.linalg.cholesky(V0)
        self.register_buffer('L', L)
        self.register_buffer('log_det_V0', 2.0 * torch.log(torch.diagonal(L)).sum())
        self.register_buffer('_log2', torch.tensor(math.log(2.0), dtype=mu0.dtype, device=mu0.device))
        self.log_2pi_d = float(self.d) * math.log(2.0 * math.pi)

    def log_prob(self, theta):
        """
        Compute the joint log-probability log p(beta, sigma^2) with a change of
        variables from sigma^2 to log_sigma.

        Args:
            theta (Tensor): Input tensor of shape (..., d + 1), where:
                - theta[..., :d] corresponds to beta
                - theta[..., d] corresponds to log_sigma

        Returns:
            Tensor: Log-probability values with shape (...,).
        """
        beta = theta[..., :self.d]
        log_sigma = theta[..., self.d]
        sigma2 = torch.exp(2.0 * log_sigma)
        sigma2 = torch.clamp(sigma2, min=1e-12)

        lp_sigma2 = (self.a * torch.log(self.b) - torch.lgamma(self.a)
                     - (self.a + 1.0) * torch.log(sigma2)
                     - self.b / sigma2)

        # Mahalanobis distance
        diff = beta - self.mu0
        z = torch.linalg.solve_triangular(self.L, diff.unsqueeze(-1), upper=False).squeeze(-1)
        maha = (z * z).sum(dim=-1)

        log_det_total = self.log_det_V0 + self.d * torch.log(sigma2)
        lp_beta = -0.5 * (self.log_2pi_d + log_det_total + maha / sigma2)

        # jacobian term
        jac = self._log2 + 2.0 * log_sigma

        return lp_sigma2 + lp_beta + jac


    def rsample(self, sample_shape=torch.Size()):
        """
        Draw reparameterized samples from the distribution.

        Args:
            sample_shape (torch.Size, optional): Shape of the sample batch.

        Returns:
            Tensor: Samples of shape sample_shape + (d + 1,), where each sample is:
                [beta, log_sigma]
        """
        gamma = torch.distributions.Gamma(self.a, self.b).rsample(sample_shape)
        sigma2 = 1.0 / gamma
        log_sigma = 0.5 * torch.log(sigma2)

        eps = torch.randn(sample_shape + (self.d,), device=self.mu0.device)
        sigma = sigma2.sqrt().unsqueeze(-1)
        beta = self.mu0 + sigma * (eps @ self.L.T)

        return torch.cat([beta, log_sigma.unsqueeze(-1)], dim=-1)
