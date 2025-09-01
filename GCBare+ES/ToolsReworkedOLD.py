import numpy as np

def update_chempot_fields(
    species_order, xi_prior, rhoclass_new, rhos_new,
    wP_prior_dict, wS_prior, 
    rho0_per_class,
    mu_dict_prior,
    gridshape, vchi_pp, vchi_ps, spat_weights,
    epsilon, eta, gamma, charges, lambdas, h_as, c_field, V_k, V_es, l_bjerrum, es_charges
):
    rhoPnew = np.zeros(gridshape)
    for species, rho_field in rhoclass_new.items():
        rhoPnew += rho_field
    rhoS_total = np.zeros(gridshape)
    for s in ['neutral', 'plus', 'minus']:
        rhoS_total += rhos_new[s]

    xi_out = xi_prior + epsilon * (rhoPnew + rhoS_total - np.ones_like(rhoPnew))

    mu_new = {}
    for species, rho_field in rhoclass_new.items():
        rho_class_current = np.sum(rho_field * spat_weights) 
        mu_new[species] = mu_dict_prior.get(species, 0.0) + eta * (rho_class_current - rho0_per_class[species])
    for solvents in ['neutral', 'plus', 'minus']:
        rho_class_current = np.sum(rhos_new[solvents] * spat_weights) 
        mu_new[solvents] = mu_dict_prior.get(s, 0.0) + eta * (rho_class_current - rho0_per_class[solvents])

    ihatc = np.fft.ifftn(np.fft.fftn(c_field)*V_es).real
    wP_out_dict = {}
    for species in rhoclass_new:
        # RESIDUE SPECIFICs:
        if species in rhoclass_new:
            h_as_total = np.zeros_like(rhoPnew)
            if species != 'pb':
                for a_key in h_as:
                    idx_in_residue = None
                    for idx, res in enumerate(species_order):
                        if res == species:
                            idx_in_residue = idx
                            break
                    if idx_in_residue is not None:
                        h_as_total += lambdas[a_key] * charges[a_key][idx_in_residue] * np.fft.ifftn(np.fft.fftn(h_as[a_key])*V_k).real
            comp_rhoP = rhoPnew * vchi_pp
            comp_rhos = rhoS_total * vchi_ps
            comp_h_as = h_as_total
            comp_es = es_charges[species]*ihatc
            wP_out_dict[species] = comp_rhoP + comp_rhos + comp_h_as+comp_es

    # Compute solvent field (for legacy output, keep wS_out as total solvent field)
    wS_out_common = vchi_ps * rhoPnew
    wP_next_dict = {}
    wS_next_dict = {}

    for solvents in wS_prior:
        wS_next_dict[solvents] = (1-gamma) * wS_prior[solvents] + gamma * (wS_out_common + xi_out+es_charges[solvents]*ihatc)
    for species in rhoclass_new:
        wP_next_dict[species] = (1-gamma) * wP_prior_dict[species] + gamma *( wP_out_dict[species] + xi_out + mu_new[species])
        
    return wP_next_dict, wS_next_dict, xi_out, mu_new


def update_chempot_fields_anderson(
    species_order, xi_prior, rhoclass_new, rhos_new,
    wP_prior_dict, wS_prior,
    rho0_per_class,
    mu_dict_prior,
    gridshape, vchi_pp, vchi_ps, spat_weights,
    epsilon, eta, gamma, charges, lambdas, h_as, c_field, V_k, V_es, l_bjerrum, es_charges,
    anderson_state,
    iteration,
    m_history=15,
    anderson_beta=1e-8,
    trigger_iter = 100,
):
    if anderson_state is None:
        anderson_state = {"w_hist": {}, "d_hist": {}, "resid_hist":{}}

    # === Compute total polymer and solvent densities ===
    rhoPnew = np.zeros(gridshape)
    for species, rho_field in rhoclass_new.items():
        rhoPnew += rho_field
    rhoS_total = np.zeros(gridshape)
    for s in ["neutral", "plus", "minus"]:
        rhoS_total += rhos_new[s]

    # === xi trial: only fluctuations ===
    xi_mean = np.mean(xi_prior)
    xi_fluct_prior = xi_prior - xi_mean
    xi_fluct_trial = (1-epsilon)*xi_fluct_prior + epsilon * ((rhoPnew + rhoS_total - 1.0) - np.mean(rhoPnew + rhoS_total - 1.0))

    # === mu update: descent only, no mixing ===
    mu_new = {}
    for species, rho_field in rhoclass_new.items():
        rho_class_current = np.sum(rho_field * spat_weights)
        mu_new[species] = (1-eta)*mu_dict_prior.get(species, 0.0) + eta * (rho_class_current - rho0_per_class[species])
    for solvents in ["neutral", "plus", "minus"]:
        rho_class_current = np.sum(rhos_new[solvents] * spat_weights)
        mu_new[solvents] = (1-eta)*mu_dict_prior.get(solvents, 0.0) + eta * (rho_class_current - rho0_per_class[solvents])

    # === Electrostatics convolution ===
    ihatc = np.fft.ifftn(np.fft.fftn(c_field) * V_es).real

    # === Trial wP ===
    wP_out_dict = {}
    for species in rhoclass_new:
        h_as_total = np.zeros_like(rhoPnew)
        if species != "pb":
            for a_key in h_as:
                idx_in_residue = None
                for idx, res in enumerate(species_order):
                    if res == species:
                        idx_in_residue = idx
                        break
                if idx_in_residue is not None:
                    h_as_total += (
                        lambdas[a_key]
                        * charges[a_key][idx_in_residue]
                        * np.fft.ifftn(np.fft.fftn(h_as[a_key]) * V_k).real
                    )
        comp_rhoP = rhoPnew * vchi_pp
        comp_rhos = rhoS_total * vchi_ps
        comp_h_as = h_as_total
        comp_es = es_charges[species] * ihatc
        wP_out_dict[species] = comp_rhoP + comp_rhos + comp_h_as + comp_es

    # === Trial wS ===
    wS_out_common = vchi_ps * rhoPnew
    wS_trial = {s: wS_out_common  + es_charges[s] * ihatc for s in wS_prior}
    wP_trial = {sp: wP_out_dict[sp] for sp in rhoclass_new}

    # === Anderson mixing helper: independent, fluctuations only ===
    '''def mix_field(name, prior, trial, it, mean_prior=0.0):
        f_prior = prior - np.mean(prior)
        f_trial = trial - np.mean(trial)
        d_k = f_trial - f_prior

        # Init history
        if name not in anderson_state["w_hist"]:
            anderson_state["w_hist"][name] = []
            anderson_state["d_hist"][name] = []
        w_hist = anderson_state["w_hist"][name]
        d_hist = anderson_state["d_hist"][name]

        if len(w_hist) >= m_history:
            w_hist.pop(0)
            d_hist.pop(0)
        w_hist.append(f_prior.copy().ravel())
        d_hist.append(d_k.copy().ravel())

        # Linear descent
        linear_update = (1-gamma)*f_prior + gamma*f_trial
        residual_linear = np.linalg.norm(f_trial - linear_update)

        # If this is a solvent field, always use linear update (no Anderson mixing)
        if name.startswith("wS_"):
            return mean_prior + linear_update

        if iteration > trigger_iter and len(d_hist) > 1:
            n_r = len(d_hist) - 1
            U = np.zeros((n_r, n_r), dtype=float)
            V = np.zeros(n_r, dtype=float)
            for m in range(1, n_r+1):
                diff_m = d_k - d_hist[-1 - m].reshape(gridshape)
                V[m-1] = np.dot(diff_m.ravel(), d_k.ravel())
                for n in range(1, n_r+1):
                    diff_n = d_k - d_hist[-1 - n].reshape(gridshape)
                    U[m-1, n-1] = np.dot(diff_m.ravel(), diff_n.ravel())
            U_reg = U + anderson_beta * np.eye(n_r)
            try:
                C = np.linalg.solve(U_reg, V)
                W_comb = f_trial.copy()
                D_comb = d_k.copy()
                for n in range(1, n_r+1):
                    W_comb += C[n-1] * (w_hist[-1 - n].reshape(gridshape) - f_prior)
                    D_comb += C[n-1] * (d_hist[-1 - n].reshape(gridshape) - d_k)
                if it > 45:
                    lam_k = min(1-0.9**(it-45), 0.35)
                else:
                    lam_k = 0.1
                mixed_anderson = W_comb + lam_k * D_comb
                residual_anderson = np.linalg.norm(f_trial - mixed_anderson)
                if residual_anderson < residual_linear:
                    print(f'Triggered Anderson: {residual_anderson}, {lam_k}, {name}')
                    return mean_prior + mixed_anderson
            except np.linalg.LinAlgError:
                pass
        return mean_prior + linear_update'''
    def mix_field(name, prior, trial, it, mean_prior=0.0):
        f_prior = prior - np.mean(prior)
        f_trial = trial - np.mean(trial)
        d_k = f_trial - f_prior

        # Init history
        if name not in anderson_state["w_hist"]:
            anderson_state["w_hist"][name] = []
            anderson_state["d_hist"][name] = []
            anderson_state["resid_hist"][name] = []   # keep track of residuals
        w_hist = anderson_state["w_hist"][name]
        d_hist = anderson_state["d_hist"][name]
        resid_hist = anderson_state["resid_hist"][name]

        if len(w_hist) >= m_history:
            w_hist.pop(0)
            d_hist.pop(0)
        w_hist.append(f_prior.copy().ravel())
        d_hist.append(d_k.copy().ravel())

        # Linear descent
        linear_update = (1-gamma)*f_prior + gamma*f_trial
        residual_linear = np.linalg.norm(f_trial - linear_update)

        # If this is a solvent field, always use linear update (no Anderson mixing)
        if name.startswith("wS_"):
            resid_hist.append(residual_linear)
            return mean_prior + linear_update

        if it > trigger_iter and len(d_hist) > 1:
            n_r = len(d_hist) - 1
            U = np.zeros((n_r, n_r), dtype=float)
            V = np.zeros(n_r, dtype=float)
            for m in range(1, n_r+1):
                diff_m = d_k - d_hist[-1 - m].reshape(gridshape)
                V[m-1] = np.dot(diff_m.ravel(), d_k.ravel())
                for n in range(1, n_r+1):
                    diff_n = d_k - d_hist[-1 - n].reshape(gridshape)
                    U[m-1, n-1] = np.dot(diff_m.ravel(), diff_n.ravel())
            U_reg = U + anderson_beta * np.eye(n_r)
            try:
                C = np.linalg.solve(U_reg, V)
                W_comb = f_trial.copy()
                D_comb = d_k.copy()
                for n in range(1, n_r+1):
                    W_comb += C[n-1] * (w_hist[-1 - n].reshape(gridshape) - f_prior)
                    D_comb += C[n-1] * (d_hist[-1 - n].reshape(gridshape) - d_k)

                # Base lambda schedule
                if it > 45:
                    lam_k = min(1 - 0.9**(it-45), 0.2)
                else:
                    lam_k = 0.1

                mixed_anderson = W_comb + lam_k * D_comb
                residual_anderson = np.linalg.norm(f_trial - mixed_anderson)

                # --- Adaptive step control ---
                if resid_hist:  # if we have a previous residual to compare
                    prev_resid = resid_hist[-1]
                    if residual_anderson >  1.0:
                        lam_k *= 0.5   # cut lambda in half if residual grows too much
                        mixed_anderson = W_comb + lam_k * D_comb
                        residual_anderson = np.linalg.norm(f_trial - mixed_anderson)
                        print(f"Adaptive step: reducing lambda to {lam_k:.3f} for {name}")

                # Store residual for next iteration
                resid_hist.append(residual_anderson)

                if residual_anderson < residual_linear:
                    print(f'Triggered Anderson: {residual_anderson:.4e}, lam={lam_k:.3f}, {name}')
                    return mean_prior + mixed_anderson

            except np.linalg.LinAlgError:
                pass
        print(f'Linear update: {gamma}, {epsilon}, {name}, deviation:={residual_linear}')
        resid_hist.append(residual_linear)
        return mean_prior + linear_update


    # === Apply mixing ===
    wS_fluct = {s: wS_trial[s] - np.mean(wS_trial[s]) for s in wS_trial}
    wP_fluct = {p: wP_trial[p] - np.mean(wP_trial[p]) for p in wP_trial}

    wS_fluct_mixed = {k: mix_field(f"wS_{k}", wS_prior[k]-np.mean(wS_prior[k]), wS_fluct[k], iteration) for k in wS_fluct}
    wP_fluct_mixed = {k: mix_field(f"wP_{k}", wP_prior_dict[k]-np.mean(wP_prior_dict[k]), wP_fluct[k], iteration) for k in wP_fluct}
    xi_out = mix_field("xi", xi_prior - xi_mean, xi_fluct_trial, iteration) +xi_mean

    wS_next_dict = {k: np.mean(wS_prior[k]) + + mu_new[k] + wS_fluct_mixed[k] +xi_out for k in wS_fluct_mixed}
    wP_next_dict = {k:  np.mean(wP_prior_dict[k]) + mu_new[k] + wP_fluct_mixed[k] +xi_out for k in wP_fluct_mixed} 

    return wP_next_dict, wS_next_dict, xi_out, mu_new, anderson_state
