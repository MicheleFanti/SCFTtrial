import numpy as np
from AndersonMixing import SmallAnderson

class HybridUpdater:
    def __init__(self, m_hist=6, beta_eta=0.0, beta_mu=0.0,
                 tol_abs=1e-3, tol_frac=1e-2, switch_iter=0):
        self.anderson_eta = SmallAnderson(m=m_hist, beta=beta_eta)
        self.anderson_mu  = SmallAnderson(m=m_hist, beta=beta_mu)
        self.tol_abs = tol_abs
        self.tol_frac = tol_frac
        self.switch_iter = switch_iter

    def compute_residuals(self, rho_class, rho0_per_class, spat_weights, mu_keys):
        # make shallow copy so we can overwrite angular classes
        copy_dict = dict(rho_class)

        total_rho = sum(np.sum(copy_dict[c_key] * spat_weights) for c_key in copy_dict)
        target_total = sum(rho0_per_class.values())
        
        res_eta = np.array([total_rho - target_total])

        # per-class residuals
        res_mu = []
        for c_key in mu_keys:
            total_rho_c = np.sum(copy_dict[c_key] * spat_weights)
            res_mu.append(total_rho_c - rho0_per_class[c_key])
        res_mu = np.array(res_mu)
        
        return res_eta, res_mu

    def update(self, it, rho_class, rho0_per_class, eta, mu, spat_weights):
        mu_keys = [c for c in rho0_per_class if c in mu]
        res_eta, res_mu = self.compute_residuals(rho_class, rho0_per_class, spat_weights, mu_keys)
        eta_vec = np.array([eta])
        mu_vec  = np.array([mu[c] for c in mu_keys])

        self.anderson_eta.push(eta_vec, res_eta)
        self.anderson_mu.push(mu_vec, res_mu)

        eta_new = self.anderson_eta.mix()[0]
        mu_new_vec = self.anderson_mu.mix()

        for i, c_key in enumerate(mu_keys):
            threshold = max(self.tol_abs, self.tol_frac * rho0_per_class[c_key])
            if abs(res_mu[i]) > threshold:
                mu[c_key] = mu_new_vec[i]
        eta = eta_new
       
        return eta, mu, res_eta, res_mu
    def skip_update(self, rho_class, rho0_per_class, eta, mu, dV):
        mu_keys = [c for c in rho0_per_class if c in mu]
        # compute residuals but discard them
        _res_eta, _res_mu = self.compute_residuals(rho_class, rho0_per_class, dV, mu_keys)

        res_eta = np.zeros_like(_res_eta)
        res_mu  = np.zeros_like(_res_mu)

        return eta, mu, res_eta, res_mu
