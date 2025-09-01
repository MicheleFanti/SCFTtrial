import numpy as np
from MainInjector import *
import matplotlib.pyplot as plt

if __name__ == "__main__":
    steps_per_residue = 9
    gridshape = (64, 64, 64, 50)
    dx = 0.75
    Lbox = dx * gridshape[0]
    box_lengths = (Lbox, Lbox, Lbox)
    b2_over_6 = dx**2

    # Fixed parameters
    vchi_ps = 1
    rhop0 = 0.1
    epsilon = 0.3
    pilot_steps = 200
    epsilon_hb = 0
    alpha_pb = 0
    relax_eta = 0.0
    vchi_pp = 0
    relax_mu = 0.3
    eps_yukawa = 0.0
    bjerrum_length = 0

    # Set output directory
    outdir = "gamma>"
    sequence = "RRRREEEE"
    '''
        "RERERERERE","RRRSSS",
        "RSEDRGSEDR",
        "EEDSSGEESS"
        "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA",  # Aβ1-42
        "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV",    # Aβ1-40
        # Shorter patchy sequences for LLPS exploration
        "LVFFAAFLVFFAAFL",  # Hydrophobic, aggregation-prone, non-charged
        "SRSRSRSRSRSRSR",   # Hydrophilic, charged patches, non-aggregating
        "EEDEEDEEDEEDEE",   # Negatively charged, polar, LLPS-prone, non-aggregating
        "LVFFSRRSSLVFFSR",  # Mixed hydrophobic + hydrophilic + charged, patchy
        "FFGGEEFFGGEEFF",   # Aromatic/hydrophobic + polar/charged, intermediate aggregation
        "GGSRSRGGFFLVFFG",  # Complex patchy motif, tests generic LLPS behavior
    '''

    # Scan over gamma values
    gamma_values = [0.01]
    results = []

    print(f"\n=== Scanning gamma values ===")
    print(f"Sequence: {sequence}")
    print(f"Parameters: vchi_ps={vchi_ps}, rhop0={rhop0}, epsilon={epsilon}")
    print(f"Grid: {gridshape}, dx={dx}, Lbox={Lbox}")
    print(f"Steps per residue: {steps_per_residue}, Pilot steps: {pilot_steps}")
    print(f"eps_yukawa: {eps_yukawa}, bjerrum_length: {bjerrum_length}\n")

    for gamma in gamma_values:
        print(f"\n--- Running for gamma={gamma:.3f} ---")
        outdir_gamma = f"gamma_{gamma:.3f}__{outdir}"
        PartialsHystory, DeltaRhoHystory, LDVCs, LDVCmaxs, LDVCmins, Broken, PS = main(steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, vchi_pp, vchi_ps, relax_mu, gamma, epsilon, pilot_steps, outdir=None)
        result = {
            "gamma": gamma,
            "LDVCs": LDVCs,
            "LDVCmaxs": LDVCmaxs,
            "LDVCmins": LDVCmins,
            "Broken": Broken
        }
        results.append(result)

        if LDVCs is not None and not Broken:
            plt.figure(figsize=(10, 6))
            plt.plot(LDVCs, linewidth=2, label=f"gamma={gamma:.3f}")
            plt.xlabel("Iteration", fontsize=16)
            plt.ylabel("LDVC", fontsize=16)
            plt.title(f"LDVC Evolution\nSequence: {sequence}\nγ={gamma:.3f}, ε={epsilon}, vchi_ps={vchi_ps}", fontsize=18)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

            print(f"Simulation completed successfully for gamma={gamma:.3f}!")
            print(f"Final LDVC: {LDVCs[-1] if len(LDVCs) > 0 else 'N/A'}")
            print(f"Max LDVC: {max(LDVCs) if len(LDVCs) > 0 else 'N/A'}")
            print(f"Min LDVC: {min(LDVCs) if len(LDVCs) > 0 else 'N/A'}")
        else:
            print(f"Simulation failed or was broken for gamma={gamma:.3f}.")
            if Broken:
                print("Simulation was marked as broken.")
            if LDVCs is None:
                print("No LDVC data was returned.")

    # Optionally, plot all LDVC curves together for comparison
    plt.figure(figsize=(12, 8))
    for result in results:
        if result["LDVCs"] is not None and not result["Broken"]:
            plt.plot(result["LDVCs"], label=f"γ={result['gamma']:.2f}")
    plt.xlabel("Iteration", fontsize=18)
    plt.ylabel("LDVC", fontsize=18)
    plt.title(f"LDVC Evolution for Different Gamma Values\nSequence: {sequence}", fontsize=22)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()