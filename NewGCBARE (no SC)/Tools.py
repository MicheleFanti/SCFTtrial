import sys
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors

_plot_counter = 0 
import numpy as np

def initialize_rho(sequence, rho_class, rho0_per_class, gridshape, seed_type="droplets",
                   droplet_boost=0.35, droplet_sigma_frac=0.1, offset_frac=0.05, lattice_type="one"):

    Nx, Ny, Nz = gridshape
    X, Y, Z = np.meshgrid(np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij")
    sigma = droplet_sigma_frac * min(Nx, Ny, Nz)

    if seed_type == "homogeneous":
        for key in rho_class:
            base = rho0_per_class[key]
            rho_class[key] = base + 0.01*np.random.randn(Nx, Ny, Nz)
        return rho_class

    elif seed_type == "droplets":
        if lattice_type == "one":
            n_droplets = 1
            centers = [(Nx//2, Ny//2, Nz//2)]
            droplet_boost = 0.15
        else:
            raise ValueError("Unsupported lattice type")

        for key in rho_class:
            base = rho0_per_class[key]
            rho = np.full((Nx, Ny, Nz), base, dtype = np.float64)
            for cx, cy, cz in centers:
                dx_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dy_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)
                dz_offset = np.random.uniform(-offset_frac*sigma, offset_frac*sigma)

                dx2 = (X - (cx + dx_offset))**2
                dy2 = (Y - (cy + dy_offset))**2
                dz2 = (Z - (cz + dz_offset))**2
                gaussian = np.exp(-(dx2 + dy2 + dz2)/(2*sigma**2))
                rho += base * droplet_boost * gaussian

            if abs(np.mean(rho)) < 1e-6:
                 rho *= 0
            else:
                rho *= base / np.mean(rho)
            rho_class[key] = rho

        return rho_class

def precompute_diffusion(k2, b2_over_6, ds):
    return np.exp(- b2_over_6 *ds * k2)

def ft_gaussian(k, sigma, l=0): # added l=0 default for non-shifted kernels
    return np.exp(-0.5*(k*sigma)**2)*np.exp(-1j*k*l)

def ft_yukawa(k, eps, decay):
    return  eps * decay**2 / (1 + (k*decay)**2)

def make_3D_kernel(ft_func, kx3d, ky3d, kz3d, *params):
    k2 = kx3d**2 + ky3d**2 + kz3d**2
    return ft_func(np.sqrt(k2), *params)

def build_initials(sequence, steps_per_residue, l_chain, rhop0, gridshape, V):
    Nx, Ny, Nz = gridshape
    residue_counts = Counter(sequence)
    residue_classes = list(set(sequence))  # Unique and sorted residue names
    residue_classes_per_s = []
    for s in range(len(sequence)):
        for i in range(int(2/3* steps_per_residue)):
            residue_classes_per_s.append(sequence[s])
        if s < len(sequence) - 1:
            for i in range(int(2/3* steps_per_residue), steps_per_residue):
                residue_classes_per_s.append('pb')
    residue_classes.append('pb')
    rho0_per_class = {}
    # Compute density for each residue (excluding 'pb')
    for res in residue_classes:
        if res != 'pb':
            n_occ = residue_counts[res]
            rho0_per_class[res] = (((2/3)*3.8) / l_chain) * rhop0 * n_occ

    pb_density = (1/3)*(3.8/l_chain)*rhop0  # density per pb bond
    rho0_per_class['pb'] = 0
    for i in range(len(sequence)-1):
        res_left = sequence[i]
        res_right = sequence[i+1]
        rho0_per_class[res_left] = rho0_per_class.get(res_left, 0) + 0.5 * pb_density
        rho0_per_class[res_right] = rho0_per_class.get(res_right, 0) + 0.5 * pb_density
    rho_class = {res_key: np.ones((Nx, Ny, Nz)) * rho0_per_class[res_key] for res_key in residue_classes}
    rho_class = initialize_rho(sequence, rho_class, rho0_per_class, gridshape)
    print(rho0_per_class)

    return residue_classes_per_s, residue_classes, rho0_per_class, rho_class

def compute_constraint_violations(rho0_per_class, rho_class, spat_weights, V):
    total_current_rho = 0.0
    partial_diffs = []
    for c_key in rho0_per_class:
        if c_key not in ['plus', 'minus', 'neutral']:
            mean_rho =  np.sum(rho_class[c_key] * spat_weights)
            total_current_rho += mean_rho
            partial_diffs.append(mean_rho-rho0_per_class[c_key])
    total_target_rho = sum(rho0_per_class.values())

    total_diff = abs(total_current_rho - total_target_rho)
    return total_diff, partial_diffs

def compute_has(sequence, charges, rho_class, residue_classes, gridshape):
    Nx, Ny, Nz = gridshape
    h_as = {}
    for a_key in charges: 
        h_a_val = np.zeros((Nx, Ny, Nz))
        for i, res_name in enumerate(sequence): 
            if res_name in rho_class:
                h_a_val += rho_class[res_name] * charges[a_key][i]
        h_as[a_key] = h_a_val
    return h_as

def compute_c(sequence, charges, rho_class, rho_s, residue_classes, gridshape):
    c = np.zeros_like(rho_s['neutral'])
    for residue in rho_class:
        c += rho_class[residue] * charges[residue]
    for species in rho_s:
        c += rho_s[species] * charges[species]
    return c

def plot_densities(
    sequence, rho_class, rhoS, gridshape, it, vchi_pp, vchi_ps, epsilon, gamma, relax_mu, rhop0, eps_yukawa, bjerrum_length, outdir
):
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    import numpy as np
    import os
    import math

    Nx, Ny, Nz = gridshape

    # Plot all polymer classes
    plot_classes = list(rho_class.keys())
    if outdir is None:
        outdir = "density_outputs_" + sequence
    # Organize output directory by vchi_ps value inside a "density_plots" folder
    density_plots_folder = os.path.join(outdir, "density_plots")
    vchi_folder = os.path.join(density_plots_folder, f"vchi_pp_{vchi_pp}_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}")
    os.makedirs(vchi_folder, exist_ok=True)

    # Only save plots (not density .npz) in the vchi_ps folder, as per instructions
    plotfile =  os.path.join(
        density_plots_folder,
        f"eps_yukawa_{eps_yukawa}_bjlen_{bjerrum_length}_it:{it}_||||_vchi_ps_{vchi_ps}_rhop0_{rhop0}_epsilon_{epsilon}.png"
    )
    save_dict = {}

    # Include solvent in plotting
    all_keys = plot_classes
    all_keys.extend(['neutral', 'plus', 'minus'])

    n_plots = len(all_keys)
    # Choose a grid layout: up to 3 columns, enough rows
    ncols = 3
    nrows = math.ceil(n_plots / ncols)
    fig = plt.figure(figsize=(8 * ncols, 7 * nrows))

    for idx, c_key in enumerate(all_keys):
        ax = fig.add_subplot(nrows, ncols, idx + 1, projection='3d')

        if c_key in ['neutral', 'plus', 'minus']:
            rho_plot = rhoS[c_key]
        else:
            rho_plot = rho_class[c_key]

        save_dict[c_key] = rho_plot  # store density

        xs, ys, zs = np.indices(rho_plot.shape)
        xs = xs.flatten()
        ys = ys.flatten()
        zs = zs.flatten()
        values = rho_plot.flatten()

        # Compute mean and deviations from mean
        mean_val = np.mean(values)
        deviations = values - mean_val

        # Only plot points with deviation magnitude >= threshold
        # Adaptive threshold: 5% of max(abs(deviations)), but at least 0.01
        max_dev = np.max(np.abs(deviations))
        adaptive_thresh = max(0.001, 0.001 * max_dev) if max_dev > 0 else 0.01
        mask = np.abs(deviations) >= adaptive_thresh
        xs_masked = xs[mask]
        ys_masked = ys[mask]
        zs_masked = zs[mask]
        deviations_masked = deviations[mask]

        if len(deviations_masked) == 0:
            # If no points above threshold, skip plotting for this class
            ax.set_title(f"Class: {c_key} (no deviations ≥ {adaptive_thresh:.3f})\nMean: {mean_val:.4f}")
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_xlim(0, Nx)
            ax.set_ylim(0, Ny)
            ax.set_zlim(0, Nz)
            continue

        # Use a diverging colormap for deviations (e.g., 'seismic')
        sc = ax.scatter(
            xs_masked, ys_masked, zs_masked,
            c=deviations_masked, cmap='seismic', s=2, alpha=0.3
        )
        ax.set_title(f"Class: {c_key}\nMean: {mean_val:.4f}")
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xlim(0, Nx)
        ax.set_ylim(0, Ny)
        ax.set_zlim(0, Nz)

        # Add colorbar for deviation intensity
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.05)
        cbar.set_label('Deviation from Mean')

    plt.tight_layout()
    plt.suptitle(
        f"3D Density Deviations (it={it}, vchi_pp={vchi_pp}, vchi_ps={vchi_ps}, eps={epsilon}, gamma={gamma}, mu={relax_mu}, rhop0={rhop0})",
        fontsize=18, y=1.02
    )
    plt.savefig(plotfile, bbox_inches='tight')
    print(f"Saved plot to {plotfile}")

    plt.close(fig)
