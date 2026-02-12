# import torch

# class NormalInvGamma(torch.nn.Module):
#     def __init__(self, mean, cov, shape, rate):
#         super().__init__()
#         self.mean = mean
#         self.cov = cov
#         self.cov_chol = torch.linalg.cholesky(cov)
#         self.dim = mean.numel()

#         self.shape = shape
#         self.rate = rate
#         self.gamma_dist = torch.distributions.Gamma(self.shape, self.rate)

#     def rsample(self):
#         gamma_sample = self.gamma_dist.rsample()
#         sigma2 = 1.0 / gamma_sample
#         log_sigma2 = torch.log(sigma2)

#         eps = torch.randn(self.dim)
#         beta = self.mean + torch.sqrt(sigma2) * (eps @ self.cov_chol.T)

#         return torch.cat([beta, log_sigma2])
    
#     def log_prob(self, theta):
#         beta = theta[:self.dim]
#         log_sigma2 = theta[self.dim]
#         sigma2 = torch.exp(log_sigma2).clamp(min=1e-12)

#         lp_sigma2 = (self.shape * torch.log(self.rate) 
#                      - torch.lgamma(self.shape)
#                      - (self.shape + 1.0) * log_sigma2 
#                      - self.rate / sigma2)

#         diff = beta - self.mean
#         z = torch.linalg.solve_triangular(self.cov_chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
#         maha = (z**2).sum(dim=-1)
#         log_det_cov = 2.0 * torch.log(torch.diagonal(self.cov_chol)).sum()
#         log_det_total = self.dim * log_sigma2 + log_det_cov
#         lp_beta = -0.5 * (self.dim * torch.log(torch.tensor(2.0 * torch.pi)) + log_det_total + maha / sigma2)

#         jacobian = log_sigma2

#         return lp_sigma2 + lp_beta + jacobian
import math
import torch


class NormalInvGamma(torch.nn.Module):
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
        beta = theta[..., :self.d]
        log_sigma = theta[..., self.d]
        sigma2 = torch.exp(2.0 * log_sigma)
        sigma2 = torch.clamp(sigma2, min=1e-12)

        lp_sigma2 = (self.a * torch.log(self.b) - torch.lgamma(self.a)
                     - (self.a + 1.0) * torch.log(sigma2)
                     - self.b / sigma2)

        diff = beta - self.mu0
        z = torch.linalg.solve_triangular(self.L, diff.unsqueeze(-1), upper=False).squeeze(-1)
        maha = (z * z).sum(dim=-1)

        log_det_total = self.log_det_V0 + self.d * torch.log(sigma2)
        lp_beta = -0.5 * (self.log_2pi_d + log_det_total + maha / sigma2)

        jac = self._log2 + 2.0 * log_sigma

        return lp_sigma2 + lp_beta + jac


    def rsample(self, sample_shape=torch.Size()):
        gamma = torch.distributions.Gamma(self.a, self.b).rsample(sample_shape)
        sigma2 = 1.0 / gamma
        log_sigma = 0.5 * torch.log(sigma2)

        eps = torch.randn(sample_shape + (self.d,), device=self.mu0.device)
        sigma = sigma2.sqrt().unsqueeze(-1)
        beta = self.mu0 + sigma * (eps @ self.L.T)

        return torch.cat([beta, log_sigma.unsqueeze(-1)], dim=-1)
