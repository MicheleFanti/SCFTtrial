import numpy as np

def update_chempot_fields(
    species_order, xi_prior, rhoclass_new, rhos_new,
    wP_prior_dict, wS_prior, 
    rho0_per_class,
    mu_dict_prior,
    gridshape, vchi_pp, vchi_ps, spat_weights,
    epsilon, eta, gamma, charges, lambdas, h_as, c_field, V_k, V_es, l_bjerrum, es_charges):
    
    # === Compute total polymer and solvent densities ===
    rhoPnew = np.zeros(gridshape)
    for species, rho_field in rhoclass_new.items():
        rhoPnew += rho_field
    
    rhoS_total = np.zeros(gridshape)
    for s in ["neutral", "plus", "minus"]:
        rhoS_total += rhos_new[s]

    # === xi trial: only fluctuations ===
    xi_fluct_prior = xi_prior - np.mean(xi_prior)
    xi_fluct_trial = (1-epsilon)*xi_fluct_prior + epsilon * ((rhoPnew + rhoS_total - 1.0) - np.mean(rhoPnew + rhoS_total - 1.0))
    xi_out = xi_fluct_trial - np.mean(xi_fluct_trial)  # linear update

    # === mu update: linear descent ===
    mu_new = {}
    for species, rho_field in rhoclass_new.items():
        rho_class_current = np.sum(rho_field * spat_weights)
        mu_new[species] = (1-eta)*mu_dict_prior.get(species, 0.0) + eta*(rho_class_current - rho0_per_class[species])
    for solvents in ["neutral", "plus", "minus"]:
        rho_class_current = np.sum(rhos_new[solvents] * spat_weights)
        mu_new[solvents] = (1-eta)*mu_dict_prior.get(solvents, 0.0) + eta*(rho_class_current - rho0_per_class[solvents])

    # === Electrostatics convolution ===
    ihatc = np.fft.ifftn(np.fft.fftn(c_field) * V_es).real

    # === Trial wP ===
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
                    h_as_total += (
                        lambdas[a_key]
                        * charges[a_key][idx_in_residue]
                        * np.fft.ifftn(np.fft.fftn(h_as[a_key]) * V_k).real
                    )
        # Compute each mean interaction term for diagnostics
        mean_polymer = np.mean(rhoPnew * vchi_pp)
        mean_solvent = np.mean(rhoS_total * vchi_ps)
        mean_h_as = np.mean(h_as_total)
        mean_es = np.mean(es_charges[species]*ihatc)
        total_mean = mean_polymer + mean_solvent + mean_h_as + mean_es

        # Print out the relative weight of each mean interaction term
        if total_mean != 0:
            print(f"[{species}] Mean interaction terms (relative weights):")
            print(f"  Polymer: {mean_polymer/total_mean:.3f}, Solvent: {mean_solvent/total_mean:.3f}, h_as: {mean_h_as/total_mean:.3f}, ES: {mean_es/total_mean:.3f}")
        else:
            print(f"[{species}] Mean interaction terms: Polymer={mean_polymer}, Solvent={mean_solvent}, h_as={mean_h_as}, ES={mean_es} (total mean is zero)")

        wP_trial[species] = rhoPnew * vchi_pp + rhoS_total * vchi_ps + h_as_total + es_charges[species]*ihatc

    # === Trial wS ===
    wS_trial = {s: rhoPnew * vchi_ps + es_charges[s]*ihatc for s in wS_prior}

    # === Linear descent mixing ===
    wP_next_dict = {
        k: (1-gamma)*(wP_prior_dict[k] - np.mean(wP_prior_dict[k])) +
           gamma*(wP_trial[k] - np.mean(wP_trial[k])) + xi_out + mu_new[k]
        for k in wP_trial
    }
    wS_next_dict = {
        k: (1-gamma)*(wS_prior[k] - np.mean(wS_prior[k])) +
           gamma*(wS_trial[k] - np.mean(wS_trial[k])) + xi_out + mu_new[k]
        for k in wS_trial
    }

    return wP_next_dict, wS_next_dict, xi_out, mu_new
