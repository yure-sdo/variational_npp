import torch
from lognc import lognc_fn

class VariationalNPP(torch.nn.Module):
    def __init__(self, dim_theta, log_lik_curr, log_lik_hist,
                 prior_theta, prior_eta, sgld_sampler):
        super().__init__()

        self.dim_theta = dim_theta
        self.dim_joint = dim_theta + 1

        self.log_lik_curr = log_lik_curr
        self.log_lik_hist = log_lik_hist
        self.prior_theta = prior_theta
        self.prior_eta = prior_eta
        self.sgld = sgld_sampler

        # Variational parameters
        self.mu = torch.nn.Parameter(torch.zeros(self.dim_joint))
        self.L_raw = torch.nn.Parameter(0.0 * torch.eye(self.dim_joint))

    def get_q_dist(self):
        L_tril = torch.tril(self.L_raw, diagonal=-1)
        L_diag = torch.nn.functional.softplus(torch.diagonal(self.L_raw))
        L = L_tril + torch.diag(L_diag)
        return torch.distributions.MultivariateNormal(self.mu, scale_tril=L)

    def elbo_grad(self, n_samples = 1):
        q = self.get_q_dist()
        elbo_acc = 0.0

        for _ in range(n_samples):
            sample = q.rsample()
            theta = sample[:self.dim_theta]
            alpha = sample[self.dim_theta]
            eta = torch.sigmoid(alpha)

            grad_log_c0 = self.sgld.sample_step(eta)

            ll_curr = self.log_lik_curr(theta)
            ll_hist = self.log_lik_hist(theta)
            l_prior_theta = self.prior_theta.log_prob(theta)
            l_prior_eta = self.prior_eta.log_prob(eta)

            # Jacobian for change of vars alpha -> eta
            log_jac = -torch.log(eta) - torch.log1p(-eta)

            # ELBO from a single sample
            term = (ll_curr + eta * ll_hist + l_prior_theta + l_prior_eta
                    - eta * grad_log_c0 - log_jac)
            
            elbo_acc += term

        return (elbo_acc / n_samples) + q.entropy()
    
    def eval_elbo(self, n_samples=1000, n_points_interp=20):
        q = self.get_q_dist()
        elbo = 0.0
        logc0 = lognc_fn(n_points_interp, self.log_lik_hist, self.prior_theta)
        
        with torch.no_grad():
            for _ in range(n_samples):
                sample = q.rsample()
                theta = sample[:self.dim_theta]
                alpha = sample[self.dim_theta]
                eta = torch.sigmoid(alpha)

                ll_curr = self.log_lik_curr(theta)
                ll_hist = self.log_lik_hist(theta)
                l_prior_theta = self.prior_theta.log_prob(theta)
                l_prior_eta = self.prior_eta.log_prob(eta)

                log_jac = -torch.log(eta) - torch.log1p(-eta)

                term = (ll_curr + eta * ll_hist + l_prior_theta + l_prior_eta
                        - logc0(eta) - log_jac)
                
                elbo += term

        return ((elbo / n_samples) + q.entropy()).detach().numpy()

    def fit(
        self, 
        n_samples = 1,
        num_iter = 10000,
        max_grad_norm = 1.0,
        optimizer_cls = torch.optim.Adam,
        scheduler_cls = None,
        scheduler_kwargs = {}, 
        optimizer_kwargs = {},
    ):
        
        optimizer = optimizer_cls(self.parameters(), **optimizer_kwargs)
        scheduler = scheduler_cls(optimizer, **scheduler_kwargs) if scheduler_cls else None

        for i in range(num_iter):
            optimizer.zero_grad()
            loss = -self.elbo_grad(n_samples = n_samples)
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.mu, max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.L_raw, max_grad_norm)

            optimizer.step()
            if scheduler:
                scheduler.step()

        return self.get_q_dist(), self.eval_elbo()