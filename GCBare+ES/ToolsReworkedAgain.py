import numpy as np

def update_chempot_fields(
    species_order, xi_prior, rhoclass_new, rhos_new,
    wP_prior_dict, wS_prior, 
    rho0_per_class,
    mu_dict_prior,
    gridshape, vchi_pp, vchi_ps, spat_weights,
    epsilon, eta, gamma, charges, lambdas, h_as, c_field, V_k, V_es, l_bjerrum, es_charges):
    
    rhoPnew = np.zeros(gridshape)
    for species, rho_field in rhoclass_new.items():
        rhoPnew += rho_field
    
    rhoS_total = np.zeros(gridshape)
    for s in ["neutral", "plus", "minus"]:
        rhoS_total += rhos_new[s]

    xi_out = (1 - epsilon) * xi_prior + epsilon * (rhoPnew + rhoS_total - 1.0)

    mu_new = {}
    for species, rho_field in rhoclass_new.items():
        rho_class_current = np.sum(rho_field * spat_weights)
        mu_new[species] = (1 - eta) * mu_dict_prior.get(species, 0.0) + eta * (rho_class_current - rho0_per_class[species])
    for solvents in ["neutral", "plus", "minus"]:
        rho_class_current = np.sum(rhos_new[solvents] * spat_weights)
        mu_new[solvents] = (1 - eta) * mu_dict_prior.get(solvents, 0.0) + eta * (rho_class_current - rho0_per_class[solvents])

    ihatc = np.fft.ifftn(np.fft.fftn(c_field) * V_es).real

    wP_trial = {}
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
                    h_as_total += lambdas[a_key] * charges[a_key][idx_in_residue] * np.fft.ifftn(np.fft.fftn(h_as[a_key]) * V_k).real
        wP_trial[species] = rhoPnew * vchi_pp + rhoS_total * vchi_ps + h_as_total + es_charges[species] * ihatc

    wS_trial = {s: rhoPnew * vchi_ps + es_charges[s] * ihatc for s in wS_prior}

    wP_next_dict = {k: (1 - gamma) * wP_prior_dict[k] + gamma * wP_trial[k] + xi_out + mu_new[k] for k in wP_trial}
    wS_next_dict = {k: (1 - gamma) * wS_prior[k] + gamma * wS_trial[k] + xi_out + mu_new[k] for k in wS_trial}

    return wP_next_dict, wS_next_dict, xi_out, mu_new
