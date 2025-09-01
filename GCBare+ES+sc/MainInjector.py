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



def main(steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, vchi_pp, vchi_ps, relax_mu, gamma, epsilon, max_iter, outdir = "/Users/michele/Desktop/SCFT_Output"):
    # Parameters
    Nx, Ny, Nz, Nang = gridshape
    spatial_weights = np.ones((Nx, Ny, Nz)) * (dx**3) / np.prod(box_lengths)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dx)
    kz = 2 * np.pi * np.fft.fftfreq(Nz, d=dx)
    kx3d, ky3d, kz3d = np.meshgrid(kx, ky, kz, indexing='ij')
    Ks = (kx, ky, kz)
    Nsteps_bb = int((len(sequence)) * steps_per_residue - (1/3)*steps_per_residue)
    l_backbone = len(sequence) * 3.8 
    l_chain = l_backbone +1.5*2*len(sequence)
    V = np.prod(box_lengths)
    dV = V / (Nx * Ny * Nz)

    u_vectors, ang_weights = lebedev_grid(Nang)
    u_vectors /= np.linalg.norm(u_vectors, axis=1)[:, None]
    ang_weights /= np.sum(ang_weights)
    spat_weights = dV * np.ones((Nx, Ny, Nz)) / V



    
    ds = 1 / (Nsteps_bb) 
    print(f'DS = {ds}')
    diff_factor = precompute_diffusion(kx**2 + ky**2 + kz**2, b2_over_6, ds)

    sigma_ev = 1.6   # Excluded volume Gaussian kernel width
    decay_yukawa =0
    decay_es = 0
    eps_yukawa = 0
    bjerrum_length = 0
    K_ev = make_3D_kernel(ft_gaussian, kx3d, ky3d, kz3d, sigma_ev, 0)
    V_k = make_3D_kernel(ft_yukawa, kx3d, ky3d, kz3d, eps_yukawa, decay_yukawa)
    V_es = make_3D_kernel(ft_yukawa, kx3d, ky3d, kz3d, bjerrum_length, decay_es)
    #K_pb = make_3D_kernel(ft_gaussian,  kx3d, ky3d, kz3d, sigma_pb, l_pb)
    #K_hb = make_3D_kernel(ft_gaussian,  kx3d, ky3d, kz3d, sigma_hb, l_hb) #Maybe better considering a delta...

    residue_classes_per_s, residue_classes, rho0_per_class, rho_class, rho0_sc_class, rho_sc_class= build_initials(sequence, steps_per_residue, l_backbone, l_chain, rhop0, gridshape, V)
    charges, lambdas = gather_charges_and_lambdas(sequence)
    rho0_all = {**rho0_per_class, **rho0_sc_class}
    rho_all = {**rho_class, **rho_sc_class}
    es_charges = get_es_charges(sequence)
    total_charge = sum(es_charges.get(res, 0.0) for res in sequence)
    DeltaRhoHystory = []

    LDVCs = []
    LDVCmins = []
    LDVCmaxs = []
    rhoS = {}
    salt_fraction = 0.001

    def computerhoS_zero(rho_class, rhop0, total_charge):
        rhoP_field = 0
        for key in rho_class:
            if key in ['Nsc', 'Csc']:
                rhoP_field += np.sum(rho_class[key]*ang_weights[None, None, None, ...], axis=-1)
            else:
                rhoP_field += rho_class[key]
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

        rho0_all['plus'] = rho_plus
        rho0_all['minus'] = rho_minus
        rho0_all['neutral'] = rho_neutral

        scaling = 1.0 - rhoP_field
        rhoS['plus'] = rho_plus* scaling
        rhoS['minus'] = rho_minus * scaling
        rhoS['neutral'] = rho_neutral * scaling

        return rhoS

    computerhoS_zero(rho_all, rhop0, total_charge)
    print(f'rho0s:{rho0_all}')
    plot_densities(sequence, rho_all, rhoS, u_vectors, ang_weights, gridshape, -1, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, "/Users/michele/Desktop/SCFT_Output")
    
    w_backbone = {species: np.zeros((Nx, Ny, Nz)) for species in residue_classes}
    w_solvent = {species: np.zeros((Nx, Ny, Nz)) for species in rhoS}
    w_sidechains = {species: np.zeros((Nx, Ny, Nz, Nang)) for species in rho0_sc_class}
    PartialsHystory = {k: [0] * (max_iter+1) for k in rho0_all}
    xi_prior = np.zeros((Nx, Ny, Nz))
    mu_tot = {species: 0.0 for species in rho0_all}
    Broken = False  
    PS = False
    c_gamma = gamma

    if outdir is None:
        outdir = "density_outputs_" + sequence
    density_plots_folder = os.path.join(outdir, "density_plots")
    vchi_folder = os.path.join(density_plots_folder, f"vchi_pp_{vchi_pp}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}")
    os.makedirs(vchi_folder, exist_ok=True)
    ldvc_log_filename = os.path.join(vchi_folder, f"LDVCs_log_vchi_pp_{vchi_pp}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}_gamma_{gamma}.txt")

    ldvc_log_file = open(ldvc_log_filename, "w")
    ldvc_log_file.write("iter\tLDVC_mean\tLDVC_max\tLDVC_min\n")
    ldvc_log_file.close()

    it = -1
    nan_found = False
    for key in rho_class:
        if np.isnan(rho_class[key]).any():
            nan_found = True
            print(f"NaN detected in rho_class[{key}] at iteration {it}. Setting NaNs to zero.")
    for key in rhoS:
        if np.isnan(rhoS[key]).any():
            nan_found = True
            print(f"NaN detected in rhoS[{key}] at iteration {it}. Setting NaNs to zero.")
    for key in rho_sc_class:
        if np.isnan(rho_sc_class[key]).any():
            nan_found = True
            print(f"NaN detected in rho_sc_class[{key}] at iteration {it}. Setting NaNs to zero.")
        
    for it in range(1, max_iter+1):
        #Compute electrostatics and hydrophobicity fields
        h_as = compute_has(sequence, charges, rho_class, residue_classes, gridshape)
        c_field = compute_c(sequence, es_charges, rho_class, rhoS, residue_classes, gridshape)
        w_backbone_dict, w_solvent, w_sidechains, xi_prior, mu_tot = update_chempot_fields(
            residue_classes, xi_prior, rho_class, rhoS, rho_sc_class, w_backbone, w_solvent, w_sidechains, 
            rho0_all, mu_tot, gridshape, vchi_pp, vchi_ps, spat_weights, ang_weights,
            epsilon, relax_mu, c_gamma,
            charges, lambdas, h_as, c_field, V_k, V_es, bjerrum_length, es_charges)
        nan_found = False
        for key in w_backbone_dict:
            if np.isnan(w_backbone_dict[key]).any():
                nan_found = True
                print(f"NaN detected in w_backbone_dict[{key}] at iteration {it}. Setting NaNs to zero.")
        # Check for NaNs in w_solvent (chemical potentials for solvent)
        for key in w_solvent:
            if np.isnan(w_solvent[key]).any():
                nan_found = True
                print(f"NaN detected in w_solvent[{key}] at iteration {it}. Setting NaNs to zero.")
        # Check for NaNs in w_sidechains (chemical potentials for sidechains)
        for key in w_sidechains:
            if np.isnan(w_sidechains[key]).any():
                nan_found = True
                print(f"NaN detected in w_sidechains[{key}] at iteration {it}. Setting NaNs to zero.")
        def w_backbone_per_s(s):
            return w_backbone_dict[residue_classes_per_s[s]]
        rho_class_new, rho_sc_new, Q = propagate_closed(rho0_all, w_sidechains, w_backbone_per_s, diff_factor, ds, box_lengths,
                     residue_classes_per_s, u_vectors, ang_weights, Ks,
                     Nsteps_bb, steps_per_residue, dx, sidechains_length=1.5)
        for solvents in rhoS:
            rhoS[solvents] = rho0_all[solvents]*np.exp(-w_solvent[solvents])/Q
        for key in rho_class:
            print(f'KEY:{key}')
            rho_class[key] = rho_class_new[key]
        for key in rho_sc_class:
            print(f'KEY:{key}')
            rho_sc_class[key] = rho_sc_new[key]

        total_pol_diff, partial_diffs = compute_constraint_violations(rho0_all, rho_class, rho_sc_class, rhoS, spat_weights, ang_weights, V)
        DeltaRhoHystory.append(total_pol_diff)
        for idx, key in enumerate(rho0_all):
            PartialsHystory[key][it] = partial_diffs[idx]
        local_density_violation = np.copy(sum(rhoS.values()))
        for key in rho_class:
            local_density_violation += rho_class[key]
        for key in rho_sc_class:
            local_density_violation += np.sum(rho_sc_class[key]*ang_weights[None, None, None, ...], axis=-1)
        
        LDVC_max = np.max(local_density_violation)
        LDVC_min = np.min(local_density_violation)
        LDVC_mean = np.mean(local_density_violation)
        LDVCs.append(LDVC_mean)
        LDVCmaxs.append(LDVC_max)
        LDVCmins.append(LDVC_min)
        ldvc_log_file = open(ldvc_log_filename, "a")
        ldvc_log_file.write(f"{it}\t{LDVC_mean:.8f}\t{LDVC_max:.8f}\t{LDVC_min:.8f}\n")
        ldvc_log_file.close()

        # Instead of breaking, set all NaN elements in rho_class and rhoS to zero and continue
        nan_found = False
        for key in rho_class:
            if np.isnan(rho_class[key]).any():
                nan_found = True
                print(f"NaN detected in rho_class[{key}] at iteration {it}. Setting NaNs to zero.")
                rho_class[key] = np.nan_to_num(rho_class[key], nan=0.0)
        for key in rhoS:
            if np.isnan(rhoS[key]).any():
                nan_found = True
                print(f"NaN detected in rhoS[{key}] at iteration {it}. Setting NaNs to zero.")
                rhoS[key] = np.nan_to_num(rhoS[key], nan=0.0)
        for key in rho_sc_class:
            if np.isnan(rho_sc_class[key]).any():
                nan_found = True
                print(f"NaN detected in rho_sc_class[{key}] at iteration {it}. Setting NaNs to zero.")
                rho_sc_class[key] = np.nan_to_num(rho_sc_class[key], nan=0.0)
        if nan_found:
            Broken = True
            print(f'NaNs were found and set to zero: {it}, {vchi_ps}, GAMMA = {c_gamma}')
        if it % 1 == 0:
            print(f'Iter {it}: LDVC mean/max/min={LDVC_mean:.4f}/{LDVC_max:.4f}/{LDVC_min:.4f}, gamma={c_gamma:.4f}, epsilon={epsilon:.4f}, vchi_ps = {vchi_ps}')
        if it % 20 == 0:
            plot_densities(sequence, rho_class, rhoS, gridshape, it, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, outdir)
    
    
    if not Broken:
        plot_densities(sequence, rho_class, rhoS, gridshape, it, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, outdir)
        total_rhoS = sum(rhoS.values())
        if np.abs(np.max(total_rhoS) - np.min(total_rhoS)) > 0.1 * np.min(total_rhoS):
            PS = True
    return PartialsHystory, DeltaRhoHystory, LDVCs, LDVCmaxs, LDVCmins, Broken, PS



'''if it > 100 and it < 110:
    Nx, Ny, Nz = gridshape
    center = np.array([Nx//2, Ny//2, Nz//2])
    sigma_bump = 0.1 * min(Nx, Ny, Nz)
    max_factor = 1.3
    A = 1.0 + (max_factor-1.0) * (it-100)/10  # scales from 1 → 1.25 over ~15 iterations

    X, Y, Z = np.meshgrid(np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing='ij')
    delta_rho_total = np.zeros_like(X, dtype=float)

    # Compute normalized Gaussian
    r_sq = (X - center[0])**2 + (Y - center[1])**2 + (Z - center[2])**2
    gaussian = np.exp(-r_sq/(2*sigma_bump**2))
    gaussian = 1.0 + (A-1.0) * (gaussian/gaussian.max())  # multiplicative factor >1 inside

    for key in rho_class:
        rho_class[key] *= gaussian
        delta_rho_total += rho_class[key] - rho_class[key]/gaussian  # total increment

    # Rescale solvent densities to maintain incompressibility
    rhoS_sum = sum(rhoS.values())
    for s in rhoS:
        rhoS[s] /= np.mean(rhoS[s])  # optional local normalization to preserve average?
        rhoS[s] -= delta_rho_total * (rhoS[s]/rhoS_sum)'''