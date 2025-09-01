import sys
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import os
import math

_plot_counter = 0 
def initialize_rho(sequence, rhosc_class, rho0_sc_class, rho_class, rho0_per_class,
                   gridshape, seed_type="droplets", droplet_boost=0.35, droplet_sigma_frac=0.1,
                   offset_frac=0.05, lattice_type="one"):

    Nx, Ny, Nz, Nang = gridshape
    X, Y, Z = np.meshgrid(np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij")
    sigma = droplet_sigma_frac * min(Nx, Ny, Nz)

    if seed_type == "droplets":
        if lattice_type == "one":
            n_droplets = 1
            centers = [(Nx//2, Ny//2, Nz//2)]
            droplet_boost = 0.15
        else:
            raise ValueError("Unsupported lattice type")

        # Initialize regular spatial densities
        for key in rho_class:
            base = rho0_per_class[key]
            rho = np.full((Nx, Ny, Nz), base, dtype = float)
            for cx, cy, cz in centers:
                dx_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dy_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dz_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)

                dx2 = (X - (cx + dx_offset))**2
                dy2 = (Y - (cy + dy_offset))**2
                dz2 = (Z - (cz + dz_offset))**2
                gaussian = np.exp(-(dx2 + dy2 + dz2)/(2*sigma**2))
                rho += base * droplet_boost * gaussian
            mean_rho = np.mean(rho)
            if mean_rho != 0:
                rho *= base / mean_rho
            else:
                rho[:] = 0
            rho_class[key] = rho

        # Initialize single-chain densities (4D: x,y,z,angle)
        for key in rhosc_class:
            base_sc = rho0_sc_class[key]
            # Start isotropic in angle
            rho_sc = np.full((Nx, Ny, Nz, Nang), base_sc, dtype = float)
            for cx, cy, cz in centers:
                dx_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dy_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dz_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)

                dx2 = (X - (cx + dx_offset))**2
                dy2 = (Y - (cy + dy_offset))**2
                dz2 = (Z - (cz + dz_offset))**2
                spatial_gaussian = np.exp(-(dx2 + dy2 + dz2)/(2*sigma**2))
                # Broadcast Gaussian to all angles
                rho_sc += base_sc * droplet_boost * spatial_gaussian[..., None]

            # Normalize spatially to preserve average base_sc
            spatial_mean = np.mean(rho_sc, axis=(0,1,2), keepdims=True)
            if np.all(spatial_mean == 0):
                rho_sc[:] = 0
            else:
                rho_sc *= base_sc / spatial_mean
            rhosc_class[key] = rho_sc

    return rho_class, rhosc_class
def lebedev_grid(N_ang):
        i = np.arange(0, N_ang)
        phi = 2.0 * np.pi * i / ((1 + np.sqrt(5)) / 2.0)
        z = 1.0 - (2.0*i + 1.0)/N_ang
        r = np.sqrt(1.0 - z*z)
        u = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
        w = np.ones(N_ang) * (4*np.pi / N_ang)
        return u, w
        
def precompute_diffusion(k2, b2_over_6, ds):
    return np.exp(- b2_over_6 *ds * k2)

def ft_gaussian(k, sigma, l=0): 
    return np.exp(-0.5*(k*sigma)**2)*np.exp(-1j*k*l)

def ft_yukawa(k, eps, decay):
    return  eps * decay**2 / (1 + (k*decay)**2)

def make_3D_kernel(ft_func, kx3d, ky3d, kz3d, *params):
    k2 = kx3d**2 + ky3d**2 + kz3d**2
    return ft_func(np.sqrt(k2), *params)

def build_angular_kernel(N_ang, u_vectors, theta_0):
    kernel = np.zeros((N_ang, N_ang))
    for idxu, u in enumerate(u_vectors): 
        for idxv, v in enumerate(u_vectors): 
            kernel[idxu, idxv] = (np.tensordot(u, v, axes=([0], [0])) - np.cos(theta_0))**2
    return kernel

def build_initials(sequence, steps_per_residue, l_backbone, l_chain, rhop0, gridshape, V):
    Nx, Ny, Nz, Nang = gridshape
    residue_counts = Counter(sequence)
    residue_classes = list(set(sequence)) 
    sc_keys = ['Nsc', 'Csc']

    residue_classes_per_s = []
    for s in range(len(sequence)):
        for i in range(int(2/3* steps_per_residue)):
            residue_classes_per_s.append(sequence[s])
        if s < len(sequence) - 1:
            for i in range(int(2/3* steps_per_residue), steps_per_residue):
                residue_classes_per_s.append('pb')
    residue_classes.append('pb')
    rho0_per_class = {}
    rho0_sc_class = {}
    for res in residue_classes:
        if res != 'pb':
            n_occ = residue_counts[res]
            rho0_per_class[res] = (((2/3)*3.8) / l_chain) * rhop0 * n_occ

    pb_density = (1/3)*(3.8/l_chain)*rhop0  
    rho0_per_class['pb'] = 0
    for i in range(len(sequence)-1):
        res_left = sequence[i]
        res_right = sequence[i+1]
        rho0_per_class[res_left] = rho0_per_class.get(res_left, 0) + 0.5 * pb_density
        rho0_per_class[res_right] = rho0_per_class.get(res_right, 0) + 0.5 * pb_density
    for keys in sc_keys:
        rho0_sc_class[keys] = (l_chain - l_backbone)/(l_chain*len(sc_keys)) *rhop0

    rho_class = {res_key: np.ones((Nx, Ny, Nz)) * rho0_per_class[res_key] for res_key in residue_classes}
    rho_sc_class = {res_key: np.ones((Nx, Ny, Nz, Nang))* rho0_sc_class[res_key] for res_key in sc_keys}
    rho_class, rho_sc_class = initialize_rho(sequence, rho_sc_class, rho0_sc_class, rho_class, rho0_per_class,gridshape)

    return residue_classes_per_s, residue_classes, rho0_per_class, rho_class, rho0_sc_class, rho_sc_class

def compute_constraint_violations(rho0_all, rho_class, rho_sc_class, rhoS, spat_weights, ang_weights, V):
    """
    Computes constraint violations for backbone, sidechain, and solvent densities.
    Returns the total density violation and a list of partial violations for each class.
    """
    # Separate keys for each type
    backbone_keys = [k for k in rho0_all if k not in ['plus', 'minus', 'neutral', 'Nsc', 'Csc']]
    sidechain_keys = [k for k in rho0_all if k in ['Nsc', 'Csc']]
    solvent_keys = ['plus', 'minus', 'neutral']

    partial_diffs = []
    total_current_rho = 0.0
    total_target_rho = 0.0

    # Backbone (polymer) classes
    for c_key in backbone_keys:
        # Integrate over space for backbone densities
        mean_rho = np.sum(rho_class[c_key] * spat_weights)
        total_current_rho += mean_rho
        total_target_rho += rho0_all[c_key]
        partial_diffs.append(mean_rho - rho0_all[c_key])

    # Sidechains: integrate over space and angles
    for sc_key in sidechain_keys:
        # rho_sc_class[sc_key] shape: (Nx, Ny, Nz, Nang)
        mean_rho_sc = np.sum(rho_sc_class[sc_key] * spat_weights[..., None] * ang_weights[None, None, None, :])
        total_current_rho += mean_rho_sc
        total_target_rho += rho0_all[sc_key]
        partial_diffs.append(mean_rho_sc - rho0_all[sc_key])

    # Solvent: integrate over space
    for s_key in solvent_keys:
        mean_rho_s = np.sum(rhoS[s_key] * spat_weights)
        partial_diffs.append(mean_rho_s - rho0_all[s_key])

    total_diff = abs(total_current_rho - total_target_rho)
    return total_diff, partial_diffs

def compute_has(sequence, charges, rho_class, residue_classes, gridshape):
    Nx, Ny, Nz, Nang = gridshape
    h_as = {}
    aa_to_idx = {aa:i for i,aa in enumerate(sequence)}
    for a_key in charges: 
        h_a_val = np.zeros((Nx, Ny, Nz))
        for res_name in residue_classes: 
            if res_name in rho_class: 
                res_idx_in_charges = aa_to_idx.get(res_name, -1) 
                if res_idx_in_charges != -1: 
                    h_a_val += rho_class[res_name] * charges[a_key][res_idx_in_charges]
        h_as[a_key] = h_a_val
    return h_as
def compute_c(sequence, charges, rho_class, rho_s, residue_classes, gridshape):
    c = np.zeros_like(rho_s['neutral'])
    for residue in rho_class:
        c += rho_class[residue]*charges[residue]
    for species in rho_s:
        c+= rho_s[species]*charges[species]
    return c

    
def plot_densities(sequence, rho_class, rhoS, u_vectors, ang_weights, gridshape, it, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, outdir):
    Nx, Ny, Nz, n_ang = gridshape
    density_plots_folder = os.path.join(outdir, "density_plots")
    vchi_folder = os.path.join(density_plots_folder,
        f"vchi_pp_{vchi_pp}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}_eps_yukawa_{eps_yukawa}_bjerrum_{bjerrum_length}")
    os.makedirs(vchi_folder, exist_ok=True)

    all_keys = list(rho_class.keys()) + ['neutral', 'plus', 'minus']
    n_plots = len(all_keys)
    ncols = 3
    nrows = math.ceil(n_plots / ncols)
    fig = plt.figure(figsize=(8 * ncols, 7 * nrows))

    for idx, c_key in enumerate(all_keys):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection='3d')
        if c_key in ['neutral', 'plus', 'minus']:
            rho_plot = rhoS[c_key]
        else:
            rho_data = rho_class[c_key]
            if rho_data.ndim == 4:
                rho_plot = np.tensordot(rho_data, ang_weights, axes=([3],[0]))
            else:
                rho_plot = rho_data
        xs, ys, zs = np.indices(rho_plot.shape)
        xs = xs.flatten()
        ys = ys.flatten()
        zs = zs.flatten()
        values = rho_plot.flatten()
        mean_val = np.mean(values)
        deviations = values - mean_val
        max_dev = np.max(np.abs(deviations))
        adaptive_thresh = max(0.001, 0.001 * max_dev) if max_dev > 0 else 0.01
        mask = np.abs(deviations) >= adaptive_thresh
        xs_masked = xs[mask]
        ys_masked = ys[mask]
        zs_masked = zs[mask]
        deviations_masked = deviations[mask]
        if len(deviations_masked) == 0:
            ax.set_title(f"{c_key} (no deviation)\nMean: {mean_val:.4f}")
            ax.set_xlim(0, Nx)
            ax.set_ylim(0, Ny)
            ax.set_zlim(0, Nz)
            continue
        sc = ax.scatter(xs_masked, ys_masked, zs_masked, c=deviations_masked, cmap='seismic', s=2, alpha=0.3)
        ax.set_title(f"{c_key}\nMean: {mean_val:.4f}")
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_xlim(0, Nx); ax.set_ylim(0, Ny); ax.set_zlim(0, Nz)
        plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.05)

    plt.tight_layout()
    plt.suptitle(f"3D Density Deviations (it={it}, vchi_pp={vchi_pp}, vchi_ps={vchi_ps}, eps={epsilon}, gamma={gamma}, mu={relax_mu}, rhop0={rhop0})", fontsize=18, y=1.02)
    scatter_file = os.path.join(vchi_folder, f"density_scatter_it{it}.png")
    plt.savefig(scatter_file, bbox_inches='tight')
    plt.close(fig)

    sc_keys = [k for k in rho_class if rho_class[k].ndim == 4]
    center = (Nx//2, Ny//2, Nz//2)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    subsample = 4

    projections = [('XY', 0, 1, center[2]), ('XZ', 0, 2, center[1]), ('YZ', 1, 2, center[0])]

    for idx, key in enumerate(sc_keys):
        P = np.tensordot(rho_class[key] * ang_weights[None, None, None, :], u_vectors, axes=([3],[0]))
        for j, (plane, i1, i2, fixed_idx) in enumerate(projections):
            ax = axes[idx*3 + j]
            proj = P.take(indices=fixed_idx, axis=list(set([0,1,2])-set([i1,i2]))[0])
            proj_sub = proj[::subsample, ::subsample, :]
            X, Y = np.meshgrid(np.arange(proj_sub.shape[0]), np.arange(proj_sub.shape[1]), indexing='ij')
            ax.quiver(X, Y, proj_sub[:,:,i1], proj_sub[:,:,i2])
            ax.set_title(f"{key} {plane}")
    plt.suptitle(f"Orientational Projections (it={it}, vchi_pp={vchi_pp}, vchi_ps={vchi_ps})")
    outfile = os.path.join(vchi_folder, f"orientational_projections_it{it}.png")
    plt.savefig(outfile, bbox_inches='tight')
    plt.close(fig)
