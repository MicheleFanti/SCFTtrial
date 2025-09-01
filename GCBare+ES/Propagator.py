import numpy as np
from collections import Counter
from Tools import * 

def propagate_closed(rho0_per_class, w, diff_factor, ds, box_lengths,
                     residue_classes, Ks,
                     Nsteps_bb, steps_per_residue, gridshape):
    Nx, Ny, Nz = gridshape
    class_labels = np.unique(residue_classes)
    rho_class = {c: np.zeros((Nx, Ny, Nz)) for c in class_labels}

    q = np.zeros((Nsteps_bb, Nx, Ny, Nz))
    qdag = np.zeros_like(q)
    q[0] = np.ones(gridshape)
    qdag[Nsteps_bb-1] = np.ones(gridshape)
    for n in range(1, Nsteps_bb):
        q[n] = np.exp(-w(n)*ds) * np.fft.ifftn((diff_factor) * np.fft.fftn(q[n-1]))

    V = np.prod(box_lengths)
    dV = V / (Nx * Ny * Nz)
    spat_weights = dV * np.ones((Nx, Ny, Nz))/V
    Q = np.sum(q[Nsteps_bb-1] * spat_weights)
    for n in range(Nsteps_bb - 2, -1, -1):
        qdag[n] = np.exp(-w(n)*ds)* np.fft.ifftn(diff_factor*np.fft.fftn(qdag[n+1]))
        rho_class[residue_classes[n]] += (rho0_per_class[residue_classes[n]]/(Counter(residue_classes)[residue_classes[n]])) * q[n] * qdag[n] / Q
    rho_class[residue_classes[Nsteps_bb-1]] += (rho0_per_class[residue_classes[Nsteps_bb-1]]/(Counter(residue_classes)[residue_classes[n]])) * q[Nsteps_bb-1] * qdag[Nsteps_bb-1] / Q
    
    return rho_class, Q