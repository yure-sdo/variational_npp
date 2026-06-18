import torch
import tqdm
from lognc import lognc_fn

class VariationalNPP(torch.nn.Module):
    """
    Variational inference module for a normalised power prior (NPP) model.

    This class defines a variational approximation over a joint parameter vector:
        z = (theta, alpha)

    where:
        - theta: model parameters
        - alpha: unconstrained scalar, transformed to eta = sigmoid(alpha)

    Args:
        dim_theta (int): Dimensionality of theta.
        log_lik_curr (callable): Function computing log-likelihood of current data.
        log_lik_hist (callable): Function computing log-likelihood of historical data.
        prior_theta (Distribution): Prior distribution over theta.
        prior_eta (Distribution): Prior distribution over eta in (0, 1).
        sgld_sampler (object): Sampler providing estimates of gradients of the normalisation constant.
    """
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
        """
        Construct the variational distribution q(z) as a multivariate normal.

        Returns:
            torch.distributions.MultivariateNormal: Variational distribution q(z).
        """
        L_tril = torch.tril(self.L_raw, diagonal=-1)
        L_diag = torch.nn.functional.softplus(torch.diagonal(self.L_raw))
        L = L_tril + torch.diag(L_diag)
        return torch.distributions.MultivariateNormal(self.mu, scale_tril=L)

    def elbo_grad(self, n_samples = 1):
        """
        Estimate the Evidence Lower Bound (ELBO) using Monte Carlo samples.
        This version uses a stochastic estimate of the normalization constant
        gradient via SGLD.

        Args:
            n_samples (int, optional): Number of Monte Carlo samples.

        Returns:
            Tensor: Scalar ELBO estimate (with gradients).
        """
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

            # Jacobian for change of variables alpha -> eta
            log_jac = -torch.log(eta) - torch.log1p(-eta)

            # ELBO from a single sample
            term = (ll_curr + eta * ll_hist + l_prior_theta + l_prior_eta
                    - eta * grad_log_c0 - log_jac)
            
            elbo_acc += term

        return (elbo_acc / n_samples) + q.entropy()
    
    def eval_elbo(self, n_samples=1000, n_points_interp=20):
        """
        Evaluate the ELBO using a more accurate normalization constant estimate.
        This method replaces the SGLD approximation with an interpolated estimate
        of the log normalizing constant.

        Args:
            n_samples (int, optional): Number of Monte Carlo samples.
            n_points_interp (int, optional): Number of interpolation points for log c0(eta).

        Returns:
            float: Estimated ELBO (detached from computation graph).
        """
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

                # Jacobian for change of variables alpha -> eta
                log_jac = -torch.log(eta) - torch.log1p(-eta)

                # ELBO from a single sample
                term = (ll_curr + eta * ll_hist + l_prior_theta + l_prior_eta
                        - logc0(eta) - log_jac)
                
                elbo += term

        return ((elbo / n_samples) + q.entropy()).detach().numpy()

    def fit(
        self, 
        n_samples = 1,
        num_iter = 10000,
        return_elbo = True,
        max_grad_norm = torch.inf,
        optimizer_cls = torch.optim.Adam,
        scheduler_cls = None,
        scheduler_kwargs = {}, 
        optimizer_kwargs = {},
    ):
        """
        Optimize the variational parameters by maximizing the ELBO.

        Args:
            n_samples (int, optional): Number of Monte Carlo samples per iteration.
            num_iter (int, optional): Number of optimization iterations.
            return_elbo (bool, optional): Whether to return final ELBO estimate.
            max_grad_norm (float, optional): Maximum norm for gradient clipping.
            optimizer_cls (Optimizer, optional): Optimizer class (default: Adam).
            scheduler_cls (Scheduler, optional): Learning rate scheduler class.
            scheduler_kwargs (dict, optional): Scheduler initialization arguments.
            optimizer_kwargs (dict, optional): Optimizer initialization arguments.

        Returns:
            Distribution or (Distribution, float):
                - q(z), or
                - (q(z), ELBO estimate)
        """
        optimizer = optimizer_cls(self.parameters(), **optimizer_kwargs)
        scheduler = scheduler_cls(optimizer, **scheduler_kwargs) if scheduler_cls else None

        for i in tqdm.trange(num_iter):
            # evaluate gradient
            optimizer.zero_grad()
            loss = -self.elbo_grad(n_samples = n_samples)
            loss.backward()

            # gradient clipping
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.mu, max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.L_raw, max_grad_norm)

            optimizer.step()
            if scheduler:
                scheduler.step()

        if(return_elbo):
            return self.get_q_dist(), self.eval_elbo()
        else:
            return self.get_q_dist()