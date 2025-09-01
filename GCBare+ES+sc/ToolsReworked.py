import numpy as np

def update_chempot_fields(
    species_order, xi_prior, rhoclass_new, rhos_new, rhos_sc_new,
    wP_prior_dict, wS_prior, wSC_prior, 
    rho0_per_class,
    mu_dict_prior,
    gridshape, vchi_pp, vchi_ps, spat_weights,ang_weights,
    epsilon, eta, gamma, charges, lambdas, h_as, c_field, V_k, V_es, l_bjerrum, es_charges):
    # === Compute total polymer and solvent densities ===
    rhoPnew = np.zeros(gridshape[:3])
    for species, rho_field in rhoclass_new.items():
        rhoPnew += rho_field
    for species in rhos_sc_new:
        rhoPnew += np.sum(rhos_sc_new[species]*ang_weights[None, None, None, ...], axis=-1)
    rhoS_total = np.zeros(gridshape[:3])
    for s in ["neutral", "plus", "minus"]:
        rhoS_total += rhos_new[s]

    # === xi trial: only fluctuations ===
    xi_fluct_prior = xi_prior - np.mean(xi_prior)
    xi_fluct_trial = (1-epsilon)*xi_fluct_prior + epsilon * ((rhoPnew + rhoS_total - 1.0) - np.mean(rhoPnew + rhoS_total - 1.0))
    xi_out = xi_fluct_trial  - np.mean(xi_fluct_trial)# linear update

    # === mu update: linear descent ===
    mu_new = {}
    for species, rho_field in rhoclass_new.items():
        rho_class_current = np.sum(rho_field * spat_weights)
        mu_new[species] = (1-eta)*mu_dict_prior.get(species, 0.0) + eta * (rho_class_current - rho0_per_class[species])
    for solvents in ["neutral", "plus", "minus"]:
        rho_class_current = np.sum(rhos_new[solvents] * spat_weights)
        mu_new[solvents] = (1-eta)*mu_dict_prior.get(solvents, 0.0) + eta * (rho_class_current - rho0_per_class[solvents])
    for key in rhos_sc_new:
        rho_class_current = np.sum((np.sum(rhos_sc_new[key]*ang_weights[None, None, None, ...], axis=-1))*spat_weights)
        mu_new[key] = (1-eta)*mu_dict_prior.get(key, 0.0) + eta * (rho_class_current - rho0_per_class[key])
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
    wSC_out_dict = {}
    for key in rhos_sc_new:
        wSC_out_dict[key] = vchi_ps * rhoS_total

    # === Trial wS ===
    wS_out_common = vchi_ps * rhoPnew
    wS_trial = {s: wS_out_common  + es_charges[s] * ihatc for s in wS_prior}
    wP_trial = {sp: wP_out_dict[sp] for sp in rhoclass_new}
    wSC_trial = {key: wSC_out_dict[key] for key in rhos_sc_new}

    # === Linear descent mixing ===
    wS_next_dict = {k: (1-gamma)*(wS_prior[k]-np.mean(wS_prior[k])) + gamma*(wS_trial[k] - np.mean(wS_trial[k]))+ xi_out +mu_new[k] for k in wS_trial}
    wP_next_dict = {k: (1-gamma)*(wP_prior_dict[k]-np.mean(wP_prior_dict[k])) +gamma*(wP_trial[k] - np.mean(wP_trial[k]) )+ xi_out +mu_new[k] for k in wP_trial}
    wSC_next_dict = {k: (1-gamma)*(wSC_prior[k]-np.mean(wSC_prior[k])) +gamma*(wSC_trial[k][..., None] - np.mean(wSC_trial[k]) )+ xi_out[..., None] +mu_new[k] for k in wSC_trial}

    return wP_next_dict, wS_next_dict, wSC_next_dict, xi_out, mu_new
