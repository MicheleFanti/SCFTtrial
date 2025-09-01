try:
    import cupy as np   # xp will point to CuPy
    _ = np.zeros(1)     # test that CUDA works
    use_gpu = True
except Exception:
    import numpy as np  # xp will point to NumPy
    use_gpu = False
import sys
import json
import itertools
import os
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.integrate import lebedev_rule

from Propagator import *
from AAHydrophobic import *
import HybridMixing
from Tools import *
from ToolsReworked import *

from collections import Counter, defaultdict
import re

def main(steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, epsilon_hb, vchi_pp, vchi_ps, alpha_pb, relax_eta, relax_mu, gamma, epsilon, max_iter, eps_yukawa, bjerrum_length, outdir, adapt=False):
    # Parameters
    Nx, Ny, Nz = gridshape
    spatial_weights = np.ones((Nx, Ny, Nz)) * (dx**3) / np.prod(box_lengths)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dx)
    kz = 2 * np.pi * np.fft.fftfreq(Nz, d=dx)
    kx3d, ky3d, kz3d = np.meshgrid(kx, ky, kz, indexing='ij')
    Ks = (kx, ky, kz)

    Nsteps_bb = int((len(sequence)) * steps_per_residue - (1/3)*steps_per_residue)
    l_chain = Nsteps_bb/steps_per_residue * 3.8 + 2*0*len(sequence)
    V = np.prod(box_lengths)
    dV = V / (Nx * Ny * Nz)
    spat_weights = dV*np.ones((Nx, Ny, Nz))/V

    ds = 1 / (Nsteps_bb) # Contour step size
    print(f'DS = {ds}')
    diff_factor = precompute_diffusion(kx**2 + ky**2 + kz**2, b2_over_6, ds)

    sigma_ev = 1.6   # Excluded volume Gaussian kernel width
    decay_yukawa = 5#5# 5 # Yukawa kernel decay
    decay_es = 30#10

    K_ev = make_3D_kernel(ft_gaussian, kx3d, ky3d, kz3d, sigma_ev, 0)
    V_k = make_3D_kernel(ft_yukawa, kx3d, ky3d, kz3d, eps_yukawa, decay_yukawa)
    V_es = make_3D_kernel(ft_yukawa, kx3d, ky3d, kz3d, bjerrum_length, decay_es)
   
    residue_classes_per_s, residue_classes, rho0_per_class, rho_class= build_initials(sequence, steps_per_residue, l_chain, rhop0, gridshape, V)
    #cplot_densities(rho_class, gridshape)
    charges, lambdas = gather_charges_and_lambdas(sequence)
    
    es_charges = get_es_charges(sequence)
    print(es_charges)
    #sys.exit()
    total_charge = sum(es_charges.get(res, 0.0) for res in sequence)
    print(f' TOTAL INITIAL CHARGE IS: {total_charge}')
    #We must compute the neutral, positive and negative density rateos to keep the solution stable

    DeltaRhoHystory = []
    PartialsHystory = {k: [0] * (max_iter+1) for k in rho0_per_class}
    LDVCs = []
    LDVCmins = []
    LDVCmaxs = []
    it_freeze = 0
    rhoS = {}
    salt_fraction = 0.001

    def computerhoS_zero(rho_class, rhop0, total_charge):
        rhoP_field = sum(rho_class.values())
        k = 1.0 - rhop0
        rho_s = salt_fraction * k
        counterion_fraction = abs(total_charge) * rhop0

        if counterion_fraction + rho_s > k:
            raise ValueError("Polymer charge + salt exceeds free fraction.")

        if total_charge >= 0:
            rho_minus = rho_s + counterion_fraction
            rho_plus = rho_s
        else:
            rho_plus = rho_s + counterion_fraction
            rho_minus = rho_s

        rho_neutral = k - rho_plus - rho_minus

        rho0_per_class['plus'] = rho_plus
        rho0_per_class['minus'] = rho_minus
        rho0_per_class['neutral'] = rho_neutral

        scaling = 1.0 - rhoP_field
        rhoS['plus'] = rho_plus* scaling
        rhoS['minus'] = rho_minus * scaling
        rhoS['neutral'] = rho_neutral * scaling

        print(f'INITIAL DENSITIES -> plus: {rho_plus:.4f}, minus: {rho_minus:.4f}, neutral: {rho_neutral:.4f}, salt fraction: {rho_s:.4f}')
        
        return rhoS

    computerhoS_zero(rho_class, rhop0, total_charge)
    anderson = None
    plot_densities(sequence, rho_class, rhoS, gridshape, -1, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, outdir)
    w_backbone = {species: np.zeros((Nx, Ny, Nz)) for species in residue_classes}
    w_solvent = {species: np.zeros((Nx, Ny, Nz)) for species in rhoS}
    xi_prior = np.zeros((Nx, Ny, Nz))
    mu_tot = {species: 0.0 for species in rho0_per_class}

    Broken = False  
    PS = False
    c_gamma = gamma
    c_epsilon = epsilon

    # Adaptive gamma/epsilon parameters
    gamma_min = 0.01  # Minimum gamma for stability
    gamma_max = 0.3   # Maximum gamma for efficiency
    epsilon_min = 0.1 # Minimum epsilon for stability
    epsilon_max = 0.3  # Maximum epsilon for efficiency
    gamma_history = []
    epsilon_history = []
    ldvc_history = []
    adaptation_window = 10  # Number of iterations to look back for adaptation
    stability_threshold = 0.1  # LDVC change threshold for stability

    # Open a file to write LDVCs max/min/mean at each step
    import os
    if outdir is None:
        outdir = "density_outputs_" + sequence
    density_plots_folder = os.path.join(outdir, "density_plots")
    vchi_folder = os.path.join(
        density_plots_folder,
        f"eps_yukawa_{eps_yukawa}_bjlen_{bjerrum_length}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}"
    )
    os.makedirs(vchi_folder, exist_ok=True)
    ldvc_log_filename = os.path.join(vchi_folder, f"LDVCs_log_vchi_pp_{vchi_pp}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}_gamma_{gamma}.txt")
    # Open and write header at the start
    ldvc_log_file = open(ldvc_log_filename, "w")
    ldvc_log_file.write("iter\tLDVC_mean\tLDVC_max\tLDVC_min\tgamma\tepsilon\n")
    ldvc_log_file.close()

    for it in range(1, max_iter+1):
        h_as = compute_has(sequence, charges, rho_class, residue_classes, gridshape)
        c_field = compute_c(sequence, es_charges, rho_class, rhoS, residue_classes, gridshape)

        w_backbone_dict, w_solvent, xi_prior, mu_tot = update_chempot_fields(
            residue_classes, xi_prior, rho_class, rhoS,
            w_backbone, w_solvent, 
            rho0_per_class,
            mu_tot,
            gridshape, vchi_pp, vchi_ps, spat_weights,
            epsilon, relax_eta, c_gamma, charges, lambdas, h_as, c_field, V_k, V_es, bjerrum_length, es_charges)
        def w_backbone_per_s(s):
            return w_backbone_dict[residue_classes_per_s[s]]
        rho_class_new, Q = propagate_closed(
            rho0_per_class, w_backbone_per_s, diff_factor, ds,
            box_lengths, residue_classes_per_s, Ks,
            Nsteps_bb, steps_per_residue, gridshape
        )
        for solvents in rhoS:
            rhoS[solvents] = rho0_per_class[solvents]*np.exp(-w_solvent[solvents])/Q
        for key in rho_class:
            rho_class[key] = rho_class_new[key]

        total_diff, partial_diffs = compute_constraint_violations(rho0_per_class, rho_class, spat_weights, V)
        DeltaRhoHystory.append(total_diff)
        for idx, key in enumerate(residue_classes):
            PartialsHystory[key][it] = partial_diffs[idx]
        local_density_violation = np.copy(sum(rhoS.values()))
        for key in rho_class:
            local_density_violation += rho_class[key]
        
        LDVC_max = np.max(local_density_violation)
        LDVC_min = np.min(local_density_violation)
        LDVC_mean = np.mean(local_density_violation)
        LDVCs.append(LDVC_mean)
        LDVCmaxs.append(LDVC_max)
        LDVCmins.append(LDVC_min)
        # Store history for adaptive gamma/epsilon
        ldvc_history.append(LDVC_mean)
        gamma_history.append(c_gamma)
        epsilon_history.append(c_epsilon)

        if it % 25 == 1 or it == 1:
            ldvc_log_file = open(ldvc_log_filename, "a")
        else:
            ldvc_log_file = open(ldvc_log_filename, "a")

        ldvc_log_file.write(f"{it}\t{LDVC_mean:.8f}\t{LDVC_max:.8f}\t{LDVC_min:.8f}\t{c_gamma:.8f}\t{c_epsilon:.8f}\n")
        ldvc_log_file.close()

        if any(np.isnan(rho_class[key]).any() for key in rho_class) or any(np.isnan(rhoS[key]).any() for key in rhoS):
            Broken = True
            print(f'NaN detected at iteration {it}, simulation broken. GAMMA = {c_gamma:.4f}, EPSILON = {c_epsilon:.4f}')
            break
        if it % 1 == 0:
            means_str = ", ".join(
                f"{key}: {np.mean(rho_class[key]):.4f} (target {rho0_per_class[key]:.4f})"
                for key in rho_class
            )
            means_solvent_str = ", ".join(
                f"{key}: {np.mean(rhoS[key]):.4f} (target {rho0_per_class[key]:.4f})"
                for key in rhoS
            )
            print(f'Iter {it}: LDVC mean/max/min={LDVC_mean:.4f}/{LDVC_max:.4f}/{LDVC_min:.4f}, gamma={c_gamma:.4f}, epsilon={c_epsilon:.4f}, vchi_ps = {vchi_ps}')
            print(f'    Per-species mean densities: {means_str}')
            print(f'    Per-solvent mean densities: {means_solvent_str}')
        if it % 20 == 0:
            plot_densities(sequence, rho_class, rhoS, gridshape, it, vchi_pp, vchi_ps, c_epsilon, c_gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, outdir)
    if not Broken:
        plot_densities(sequence, rho_class, rhoS, gridshape, it, vchi_pp, vchi_ps, c_epsilon, c_gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, outdir)
        if np.abs(np.max(rhoS)-np.min(rhoS)) > 0.1*np.min(rhoS): 
            PS = True

    # Print adaptive gamma/epsilon summary
    if adapt and len(gamma_history) > 1:
        gamma_start = gamma_history[0]
        gamma_end = gamma_history[-1]
        gamma_min_used = min(gamma_history)
        gamma_max_used = max(gamma_history)
        epsilon_start = epsilon_history[0]
        epsilon_end = epsilon_history[-1]
        epsilon_min_used = min(epsilon_history)
        epsilon_max_used = max(epsilon_history)
        print(f"\n=== Adaptive Gamma/Epsilon Summary ===")
        print(f"Initial gamma: {gamma_start:.4f}, epsilon: {epsilon_start:.4f}")
        print(f"Final gamma: {gamma_end:.4f}, epsilon: {epsilon_end:.4f}")
        print(f"Gamma range: [{gamma_min_used:.4f}, {gamma_max_used:.4f}]")
        print(f"Epsilon range: [{epsilon_min_used:.4f}, {epsilon_max_used:.4f}]")
        print(f"Total gamma changes: {len([i for i in range(1, len(gamma_history)) if abs(gamma_history[i] - gamma_history[i-1]) > 0.001])}")
        print(f"Total epsilon changes: {len([i for i in range(1, len(epsilon_history)) if abs(epsilon_history[i] - epsilon_history[i-1]) > 1e-6])}")

    return PartialsHystory, DeltaRhoHystory, LDVCs, LDVCmaxs, LDVCmins, Broken, PS
