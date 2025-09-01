#!/usr/bin/env python3
"""
Simple Tester.py for MainInjector parameter scanning
"""

import os
import itertools
import numpy as np
from MainInjector import main

def run_parameter_scan(sequences, rhop0_values, salt_fractions, vchi_ps_values, 
                       vchi_pp_values, bjerrum_values, eps_yukawa_values, 
                       gamma_values, epsilon_values, gridshape, 
                       box_lengths, max_iter):
    """Run parameter scan with given parameter sets"""
    
    # Fixed parameters
    steps_per_residue = 3
    b2_over_6 = 2.4067
    dx = 1
    epsilon_hb = 0.0
    alpha_pb = 0.0
    relax_eta = 0.1
    relax_mu = 0.1
    adapt = False
    
    # Generate all combinations
    param_combinations = list(itertools.product(
        sequences, rhop0_values, salt_fractions, vchi_ps_values, 
        vchi_pp_values, bjerrum_values, eps_yukawa_values, 
        gamma_values, epsilon_values
    ))
    
    print(f"Running {len(param_combinations)} parameter combinations...")
    
    for i, (sequence, rhop0, salt_fraction, vchi_ps, vchi_pp, 
            bjerrum, eps_yukawa, gamma, epsilon) in enumerate(param_combinations):
        
        outdir = f"results/{sequence}/bj{bjerrum}_vps{vchi_ps}_eps{eps_yukawa}/g{gamma}_e{epsilon}"
        os.makedirs(outdir, exist_ok=True)
        print(f"\n[{i+1}/{len(param_combinations)}] Running: {sequence}, rhop0={rhop0}, salt={salt_fraction}")
        results = main(
            steps_per_residue, sequence, rhop0, gridshape, box_lengths,
            b2_over_6, dx, epsilon_hb, vchi_pp, vchi_ps, alpha_pb,
            relax_eta, relax_mu, gamma, epsilon, max_iter, eps_yukawa,
            bjerrum, salt_fraction, outdir
        )
        # Check results
        PartialsHystory, DeltaRhoHystory, LDVCs, LDVCmaxs, LDVCmins, Broken, PS = results
        
        if Broken:
            print(f"Failed after {len(LDVCs)} iterations")
        else:
            final_ldvc = LDVCs[-1] if LDVCs else float('inf')
            print(f" Completed: LDVC={final_ldvc:.4f}, PS={PS}")

if __name__ == "__main__":
    # Define parameter sets
    sequences = ['EEKKKEEK', 'KEKEKEKE']
    rhop0_values = [0.1]
    salt_fractions = [0.005]
    vchi_ps_values = [0]
    vchi_pp_values = [0.0]
    bjerrum_values = [3.0, 4.0]
    eps_yukawa_values = [0.0]
    gamma_values = np.linspace(0.014, 0.02, 4)
    epsilon_values = [0.1]
    
    # Customize grid and box size here
    gridshape = (64, 64, 64)  # Change grid size here
    box_lengths = (64, 64, 64)  # Change box size here
    max_iter = 250  # Change max iterations here
    
    # Run the scan
    run_parameter_scan(
        sequences, rhop0_values, salt_fractions, vchi_ps_values,
        vchi_pp_values, bjerrum_values, eps_yukawa_values,
        gamma_values, epsilon_values, gridshape, box_lengths, max_iter
    )
