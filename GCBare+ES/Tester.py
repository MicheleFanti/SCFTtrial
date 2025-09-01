import numpy as np
from MainInjector import *
import matplotlib.pyplot as plt
import itertools
import json
import os

def make_outdir(sequence, vchi_ps, epsilon, eps_yukawa, bjerrum_length, rhop0):
    # Sanitize sequence for filesystem (remove problematic characters, truncate if needed)
    safe_seq = sequence.replace("/", "_").replace("\\", "_")
    if len(safe_seq) > 20:
        safe_seq = safe_seq[:20] + "..."
    # Format all parameters into the directory name
    outdir = (
        f"ONLY_ES_SCAN/"
        f"seq_{safe_seq}"
        f"_vchi_ps_{vchi_ps:.3f}"
        f"_epsilon_{epsilon:.3f}"
        f"_epsyuk_{eps_yukawa:.3f}"
        f"_bjerrum_{bjerrum_length:.3f}"
        f"_rhop0_{rhop0:.3f}"
    )
    return outdir

def run_main_for_params(args):
    # Unpack all arguments for a single (gamma, epsilon, eps_yukawa, bjerrum_length) set
    vchi_ps, gamma, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, other_params, outdir = args
    steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, epsilon_hb, alpha_pb, relax_eta = main_args
    vchi_pp = other_params.get("vchi_pp", 0.0)
    relax_mu = other_params.get("relax_mu", 0.1)
    try:
        PartialsHystory, DeltaRhoHystory, LDVCs, LDVCmaxs, LDVCmins, Broken, PS = main(
            steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, epsilon_hb,
            vchi_pp, vchi_ps, alpha_pb, relax_eta, relax_mu, gamma, epsilon, pilot_steps, eps_yukawa, bjerrum_length, outdir
        )
    except Exception as e:
        print(f"Error in run_main_for_params: {e}")
        # If something goes wrong, treat as broken
        Broken = True
        PS = None
        LDVCs = None
    return {
        "vchi_ps": vchi_ps,
        "gamma": gamma,
        "epsilon": epsilon,
        "eps_yukawa": eps_yukawa,
        "bjerrum_length": bjerrum_length,
        "PS": PS,
        "Broken": Broken,
        "LDVCs": LDVCs if not Broken else None
    }

def adaptive_gamma_search(vchi_ps, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, other_params, outdir, 
                         gamma_max=0.01, gamma_min=0.001, max_iterations=20, tolerance=1e-4):
    steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, epsilon_hb, alpha_pb, relax_eta = main_args
    
    # Initialize search parameters
    gamma_current = gamma_max
    gamma_history = []
    results_history = []
    
    # Search parameters
    decrease_factor = 0.8  # Factor to decrease gamma when broken
    increase_factor = 1.2  # Factor to increase gamma when not PS
    ps_increase_factor = 1.1  # Smaller factor when PS is found
    
    print(f"Starting adaptive gamma search for vchi_ps={vchi_ps}, eps_yukawa={eps_yukawa}, bjerrum_length={bjerrum_length}")
    print(f"Gamma range: [{gamma_min}, {gamma_max}]")
    
    for iteration in range(max_iterations):
        print(f"\n--- Iteration {iteration + 1}/{max_iterations} ---")
        print(f"Testing gamma = {gamma_current:.6f}")
        
        # Run simulation with current gamma
        args = (vchi_ps, gamma_current, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, other_params, outdir)
        result = run_main_for_params(args)
        
        gamma_history.append(gamma_current)
        results_history.append(result)
        
        broken = result["Broken"]
        ps = result["PS"]
        
        print(f"Result: Broken={broken}, PS={ps}")
        
        if broken:
            # If broken, decrease gamma
            gamma_new = gamma_current * decrease_factor
            print(f"Broken simulation. Decreasing gamma: {gamma_current:.6f} -> {gamma_new:.6f}")
            
            # Check if we've gone too low
            if gamma_new < gamma_min:
                print(f"Gamma would go below minimum ({gamma_min}). Stopping search.")
                break
                
        elif not ps:
            # If not broken and not PS, increase gamma
            gamma_new = gamma_current * increase_factor
            print(f"No phase separation. Increasing gamma: {gamma_current:.6f} -> {gamma_new:.6f}")
            
            # Check if we've gone too high
            if gamma_new > gamma_max:
                print(f"Gamma would exceed maximum ({gamma_max}). Stopping search.")
                break
                
        else:
            # PS found! Try to find the boundary by increasing a bit more
            gamma_new = gamma_current * ps_increase_factor
            print(f"Phase separation found! Exploring boundary: {gamma_current:.6f} -> {gamma_new:.6f}")
            
            # Check if we've gone too high
            if gamma_new > gamma_max:
                print(f"Gamma would exceed maximum ({gamma_max}). Stopping search.")
                break
        
        # Check for convergence (small change in gamma)
        if abs(gamma_new - gamma_current) < tolerance:
            print(f"Converged: gamma change < {tolerance}")
            break
            
        gamma_current = gamma_new
    
    # Find the best result (prefer PS over non-PS, prefer non-broken over broken)
    best_result = None
    best_score = -1
    
    for i, result in enumerate(results_history):
        score = 0
        if not result["Broken"]:
            score += 2  # Non-broken is good
        if result["PS"]:
            score += 1  # PS is good
        
        if score > best_score:
            best_score = score
            best_result = result
    
    print(f"\n=== Adaptive Search Complete ===")
    print(f"Tested {len(gamma_history)} gamma values: {[f'{g:.6f}' for g in gamma_history]}")
    if best_result:
        print(f"Best result: gamma={best_result['gamma']:.6f}, Broken={best_result['Broken']}, PS={best_result['PS']}")
    else:
        print("No valid results found!")
    
    return best_result, gamma_history, results_history

if __name__ == "__main__":
    steps_per_residue = 9
    gridshape = (64, 64, 64)
    dx = 1.25
    Lbox = dx * gridshape[0]
    box_lengths = (Lbox, Lbox, Lbox)
    b2_over_6 = dx**2

    # Define the vchi_ps, epsilon, eps_yukawa, and bjerrum_length intervals to scan
    vchi_ps_list = np.linspace(0.3, 1.0, 3)
    rhop0_set = [0.1]
    epsilon_values = [0.05, 0.12]
    eps_yukawa_list = [1.5]  
    bjerrum_length_list = np.linspace(7, 10.5, 5)  
    
    # Adaptive gamma search parameters
    gamma_max = 0.015  # Maximum gamma to start from
    gamma_min = 0.003  # Minimum gamma to search down to
    max_gamma_iterations = 15  # Maximum iterations for gamma search
    pilot_steps = 300
    epsilon_hb = 0
    alpha_pb = 0
    relax_eta = 0.1
    vchi_pp = 0
    relax_mu = 0.1
    
    # List of sequences to iterate through
    sequences = [
        # Full-length amyloid-beta
        "DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVVIA",  # Aβ1-42
    ]
    '''"DAEFRHDSGYEVHHQKLVFFAEDVGSNKGAIIGLMVGGVV",    # Aβ1-40
        # Shorter patchy sequences for LLPS exploration
        "LVFFAAFLVFFAAFL",  # Hydrophobic, aggregation-prone, non-charged
        "SRSRSRSRSRSRSR",   # Hydrophilic, charged patches, non-aggregating
        "EEDEEDEEDEEDEE",   # Negatively charged, polar, LLPS-prone, non-aggregating
        "LVFFSRRSSLVFFSR",  # Mixed hydrophobic + hydrophilic + charged, patchy
        "FFGGEEFFGGEEFF",   # Aromatic/hydrophobic + polar/charged, intermediate aggregation
        "GGSRSRGGFFLVFFG",  # Complex patchy motif, tests generic LLPS behavior'''

    for sequence in sequences:
        print(f"\n=== Running parameter scan for sequence: {sequence} ===\n")

        # Prepare parameter combinations for adaptive gamma search
        all_combinations = []
        for vchi_ps in vchi_ps_list:
            for rhop0 in rhop0_set:
                main_args = (steps_per_residue, sequence, rhop0, gridshape, box_lengths, b2_over_6, dx, epsilon_hb, alpha_pb, relax_eta)
                for epsilon, eps_yukawa, bjerrum_length in itertools.product(
                        epsilon_values, eps_yukawa_list, bjerrum_length_list):
                    # Compose a unique outdir for each parameter set
                    outdir = make_outdir(sequence, vchi_ps, epsilon, eps_yukawa, bjerrum_length, rhop0)
                    # Optionally, create the directory if it doesn't exist
                    os.makedirs(outdir, exist_ok=True)
                    all_combinations.append((vchi_ps, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, {"vchi_pp": vchi_pp, "relax_mu": relax_mu}, outdir))

        print(f"Running adaptive gamma search for {len(all_combinations)} (vchi_ps, epsilon, eps_yukawa, bjerrum_length) combinations...")

        # Run adaptive gamma search for each combination
        results_raw = []
        all_gamma_histories = []
        all_search_results = []
        
        for i, combination in enumerate(all_combinations):
            vchi_ps, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, other_params, outdir = combination
            print(f"\n{'='*60}")
            print(f"Combination {i+1}/{len(all_combinations)}: vchi_ps={vchi_ps}, epsilon={epsilon}, eps_yukawa={eps_yukawa}, bjerrum_length={bjerrum_length}")
            print(f"{'='*60}")
            
            # Run adaptive gamma search
            best_result, gamma_history, search_results = adaptive_gamma_search(
                vchi_ps, epsilon, eps_yukawa, bjerrum_length, pilot_steps, main_args, other_params, outdir,
                gamma_max=gamma_max, gamma_min=gamma_min, max_iterations=max_gamma_iterations
            )
            
            if best_result:
                results_raw.append(best_result)
            else:
                # Add a placeholder result if no valid result found
                results_raw.append({
                    "vchi_ps": vchi_ps,
                    "gamma": None,
                    "epsilon": epsilon,
                    "eps_yukawa": eps_yukawa,
                    "bjerrum_length": bjerrum_length,
                    "PS": None,
                    "Broken": True,
                    "LDVCs": None
                })
            
            all_gamma_histories.append(gamma_history)
            all_search_results.append(search_results)

        # Group LDVCs by (gamma, epsilon, eps_yukawa, bjerrum_length)
        ldvc_curves = []
        for result in results_raw:
            gamma = result["gamma"]
            epsilon = result["epsilon"]
            vchi_ps = result["vchi_ps"]
            eps_yukawa = result["eps_yukawa"]
            bjerrum_length = result["bjerrum_length"]
            LDVCs = result.get("LDVCs", None)
            Broken = result.get("Broken", True)
            if LDVCs is not None and not Broken and gamma is not None:
                ldvc_curves.append({
                    "gamma": gamma,
                    "epsilon": epsilon,
                    "vchi_ps": vchi_ps,
                    "eps_yukawa": eps_yukawa,
                    "bjerrum_length": bjerrum_length,
                    "LDVCs": LDVCs
                })

        # Plot 1: LDVCs curves for successful simulations
        if ldvc_curves:
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
            import numpy as np

            plt.figure(figsize=(16, 10))
            colors = cm.viridis(np.linspace(0, 1, len(ldvc_curves)))
            for idx, curve in enumerate(ldvc_curves):
                label = (
                    f"γ={curve['gamma']:.4f}, ε={curve['epsilon']:.3f}, vchi_ps={curve['vchi_ps']:.2f}, "
                    f"eps_yukawa={curve['eps_yukawa']:.2f}, bjerrum_length={curve['bjerrum_length']:.2f}"
                )
                plt.plot(curve["LDVCs"], label=label, color=colors[idx], linewidth=2)

            plt.xlabel("Iteration", fontsize=18)
            plt.ylabel("LDVC", fontsize=18)
            plt.title(
                f"LDVCs for adaptive gamma search results\nSequence: {sequence}",
                fontsize=22
            )
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=9, loc='upper right', bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=True, markerscale=1)
            plt.tight_layout()
            plt.show()
        else:
            print("No successful simulations found to plot LDVCs.")

        # Plot 2: Gamma search trajectories
        if all_gamma_histories:
            plt.figure(figsize=(16, 8))
            colors = cm.viridis(np.linspace(0, 1, len(all_gamma_histories)))
            
            for idx, (gamma_history, combination) in enumerate(zip(all_gamma_histories, all_combinations)):
                vchi_ps, epsilon, eps_yukawa, bjerrum_length = combination[:4]
                label = f"vchi_ps={vchi_ps:.2f}, ε={epsilon:.3f}, eps_yukawa={eps_yukawa:.2f}, bjerrum_length={bjerrum_length:.2f}"
                plt.plot(gamma_history, 'o-', label=label, color=colors[idx], linewidth=2, markersize=4)
            
            plt.xlabel("Search Iteration", fontsize=18)
            plt.ylabel("Gamma Value", fontsize=18)
            plt.title(f"Adaptive Gamma Search Trajectories\nSequence: {sequence}", fontsize=22)
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=True)
            plt.tight_layout()
            plt.show()

        # Print summary of results
        print(f"\n{'='*80}")
        print(f"SUMMARY OF ADAPTIVE GAMMA SEARCH RESULTS")
        print(f"{'='*80}")
        successful_results = [r for r in results_raw if r["gamma"] is not None and not r["Broken"]]
        ps_results = [r for r in successful_results if r["PS"]]
        
        print(f"Total combinations tested: {len(results_raw)}")
        print(f"Successful simulations: {len(successful_results)}")
        print(f"Phase separation found: {len(ps_results)}")
        
        if ps_results:
            print(f"\nPhase separation results:")
            for result in ps_results:
                print(f"  γ={result['gamma']:.4f}, vchi_ps={result['vchi_ps']:.2f}, ε={result['epsilon']:.3f}, "
                      f"eps_yukawa={result['eps_yukawa']:.2f}, bjerrum_length={result['bjerrum_length']:.2f}")
        
        if successful_results and not ps_results:
            print(f"\nNo phase separation found in any successful simulation.")
            print(f"Best gamma values found:")
            for result in successful_results:
                print(f"  γ={result['gamma']:.4f}, vchi_ps={result['vchi_ps']:.2f}, ε={result['epsilon']:.3f}, "
                      f"eps_yukawa={result['eps_yukawa']:.2f}, bjerrum_length={result['bjerrum_length']:.2f}")