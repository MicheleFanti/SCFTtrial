import numpy as np
from collections import Counter
from Tools import * 
import math

def propagate_forward_taylor_vec(q_init, w_field, u_vecs, s, Ks, order=4):
    Nx, Ny, Nz, N_ang = w_field.shape
    kx, ky, kz = Ks
    w_fft = np.fft.fftn(w_field, axes=(0,1,2))
    q = np.empty((Nx, Ny, Nz, N_ang), dtype=np.float64)

    kx3d, ky3d, kz3d = np.meshgrid(kx, ky, kz, indexing='ij')
    ku = np.tensordot(kx3d, u_vecs[:,0], axes=0) + \
         np.tensordot(ky3d, u_vecs[:,1], axes=0) + \
         np.tensordot(kz3d, u_vecs[:,2], axes=0)

    q_init_fft = np.fft.fftn(q_init)[..., None]
    q_shifted = np.fft.ifftn(q_init_fft * np.exp(-1j*ku*s), axes=(0,1,2)).real

    q_terms = np.zeros_like(q_shifted, dtype=np.float64)
    for n in range(order+1):
        deriv_fft = (1j*ku)**n * w_fft
        deriv_real = np.fft.ifftn(deriv_fft, axes=(0,1,2)).real
        coeff = ((-1)**n) * s**(n+1) / math.factorial(n+1)
        q_terms += coeff * deriv_real

    q[...] = q_shifted * np.exp(-q_terms)
    return q

def propagate_backward_taylor_vec(q_init, w_field, u_vecs, L, s, Ks, order=4):
    Nx, Ny, Nz = q_init.shape
    N_ang = len(u_vecs)
    kx, ky, kz = Ks
    w_fft = np.fft.fftn(w_field, axes=(0,1,2))
    q = np.empty((Nx, Ny, Nz, N_ang), dtype=np.float64)

    kx3d, ky3d, kz3d = np.meshgrid(kx, ky, kz, indexing='ij')
    ku = np.tensordot(kx3d, u_vecs[:,0], axes=0) + \
         np.tensordot(ky3d, u_vecs[:,1], axes=0) + \
         np.tensordot(kz3d, u_vecs[:,2], axes=0)

    q_init_fft = np.fft.fftn(q_init)[..., None]
    q_shifted = np.fft.ifftn(q_init_fft * np.exp(1j*ku*(L-s)), axes=(0,1,2)).real

    q_terms = np.zeros_like(q_shifted, dtype=np.float64)
    for n in range(order+1):
        deriv_fft = (-1j*ku)**n * w_fft
        deriv_real = np.fft.ifftn(deriv_fft, axes=(0,1,2)).real
        coeff =   (L-s)**(n+1) / math.factorial(n+1)
        q_terms += coeff * deriv_real

    q[...] = q_shifted * np.exp(-q_terms)
    return q

def propagate_closed(rho0_per_class, w_sidechains, w, diff_factor, ds, box_lengths,
                     residue_classes, u_vectors, ang_weights, Ks,
                     Nsteps_bb, steps_per_residue, dx, sidechains_length=1.5):
    Nx, Ny, Nz, N_ang = w_sidechains['Nsc'].shape

    sequence_length = int((len(residue_classes)/steps_per_residue + 1)/2) #If there are n monomers we have 2n-1 * s.p.r. = len(residue_classes) so n = ...
    q_sidechains_finalweight_list = [
        np.tensordot(
            propagate_forward_taylor_vec(np.ones((Nx, Ny, Nz)), iw, u_vectors, sidechains_length, Ks),
            ang_weights, axes=([3], [0])
        )
        for iw in w_sidechains.values()
    ]

    class_labels = np.unique(residue_classes)
    rho_class = {c: np.zeros((Nx, Ny, Nz)) for c in class_labels}

    q = np.zeros((Nsteps_bb, Nx, Ny, Nz))
    q[0] = q_sidechains_finalweight_list[0]
    for n in range(1, Nsteps_bb):
        q[n] = np.exp(-w(n)*ds) * np.fft.ifftn((diff_factor) * np.fft.fftn(q[n-1]))
        if n % steps_per_residue == 0:
            q[n] *= q_sidechains_finalweight_list[0]
        elif n % steps_per_residue == int((2/3) * steps_per_residue):
            q[n] *= q_sidechains_finalweight_list[1]

    qdag = np.zeros_like(q)
    V = np.prod(box_lengths)
    dV = V / (Nx * Ny * Nz)
    spat_weights = dV * np.ones((Nx, Ny, Nz))/V
    Q = np.sum(q[Nsteps_bb-1] * spat_weights)

    q_sidechains_backward_initialdatum_list = np.zeros((2, Nx, Ny, Nz))
    qdag[Nsteps_bb-1] = q_sidechains_finalweight_list[1]
    q_sidechains_backward_initialdatum_list[1] += q[Nsteps_bb-1]
    for n in range(Nsteps_bb - 2, -1, -1):
        qdag[n] = np.exp(-w(n)*ds)* np.fft.ifftn(diff_factor*np.fft.fftn(qdag[n+1]))
        if n % steps_per_residue == 0:
            q_sidechains_backward_initialdatum_list[0] += qdag[n] * q[n]
            qdag[n] *= q_sidechains_finalweight_list[0]
        elif n % steps_per_residue == int((2 / 3) * steps_per_residue):
            q_sidechains_backward_initialdatum_list[1] += qdag[n] * q[n] 
            qdag[n] *= q_sidechains_finalweight_list[1]

        rho_class[residue_classes[n]] += (rho0_per_class[residue_classes[n]]/(Counter(residue_classes)[residue_classes[n]])) * q[n] * qdag[n] / Q
    rho_class[residue_classes[Nsteps_bb-1]] += (rho0_per_class[residue_classes[Nsteps_bb-1]]/(Counter(residue_classes)[residue_classes[n]])) * q[Nsteps_bb-1] * qdag[Nsteps_bb-1] / Q

    rho_sc = {key: np.zeros((Nx, Ny, Nz, N_ang), dtype=np.float64) for key in ['Nsc', 'Csc']}
    s_vals = np.linspace(0, sidechains_length, int(sidechains_length/dx)+1)
    ds = s_vals[1]-s_vals[0]
    Q_sc_N = np.sum(q_sidechains_finalweight_list[0]* spat_weights)
    Q_sc_C = np.sum(q_sidechains_finalweight_list[1] * spat_weights)
    print(f'Q_sc {Q_sc_C}, {Q_sc_N}, {Q}')

    for s in s_vals:
        fwd0 = propagate_forward_taylor_vec(np.ones((Nx, Ny, Nz)), w_sidechains['Nsc'], u_vectors, s, Ks)
        bwd0 = propagate_backward_taylor_vec(q_sidechains_backward_initialdatum_list[0], w_sidechains['Nsc'], u_vectors, sidechains_length, s, Ks)
        rho_sc['Nsc'] += ((rho0_per_class['Nsc']) / (Q_sc_N*sequence_length)) * fwd0 * bwd0 *ds/sidechains_length *1/len(s_vals)

        fwd1 = propagate_forward_taylor_vec(np.ones((Nx, Ny, Nz)), w_sidechains['Csc'], u_vectors, s, Ks)
        bwd1 = propagate_backward_taylor_vec(q_sidechains_backward_initialdatum_list[1], w_sidechains['Csc'], u_vectors, sidechains_length, s, Ks)
        rho_sc['Csc'] += ((rho0_per_class['Csc']) / (Q_sc_C*sequence_length)) * fwd1 * bwd1 *ds/sidechains_length *1/len(s_vals)

    # Print mean densities for each class (non-sidechain)
    print("Mean densities for backbone/regular classes:")
    for c in rho_class:
        print(f"  {c}: mean={np.mean(rho_class[c]):.6g}")

    # Print mean densities for sidechain classes (angularly integrated)
    print("Mean densities for sidechain classes (angularly integrated):")
    for sc in rho_sc:
        rho_sc_integrated = np.sum(rho_sc[sc]*ang_weights, axis=-1)
        print(f"  {sc}: mean={np.sum(rho_sc_integrated*spat_weights):.6g}")
    return rho_class, rho_sc, Q
