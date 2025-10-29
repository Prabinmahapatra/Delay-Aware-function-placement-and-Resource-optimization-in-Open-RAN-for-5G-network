from docplex.mp.model import Model
import numpy as np
import random

np.random.seed(42)
random.seed(42)

# === Configuration ===
max_num_SFRs = 18
num_local_DC = 4
num_regional_DC = 4
num_core_DC = 1
num_RRH = 6
var_per = 10

A = range(num_local_DC)
B = range(num_regional_DC)
C = range(num_core_DC)
K = range(num_RRH)

param_totals = {
    "yil": 1000,
    "zil": 2000,
    "yir": 5000,
    "zir": 3000,
    "yic": 8000,
    "zic": 4000,
}
fixed_param_value = {'theta': 300}
param_names = list(param_totals.keys()) + list(fixed_param_value.keys())
num_params = len(param_names)

# Infrastructure parameters (moved outside the loop)
SL = {a: 2000000 for a in A}          # Local DCs (bytes)
SR = {b: 3000000 for b in B}          # Regional DCs (bytes)
SC = {c: 4000000 for c in C}                      # Core DCs (bytes)
FL, FR, FC = 1.0, 1.0, 1.0                         # Processing factors (dimensionless)
rho_L = {a: 1000 for a in A}                       # Local DC processing capacity (ops/sec)
rho_R = {b: 5000 for b in B}                       # Regional DC processing capacity (ops/sec)
rho_C = {c: 8000 for c in C}                       # Core DC processing capacity (ops/sec)
Gamma = {k: 3 for k in K}                          # RRH capacity (dimensionless)
dL = {a: 1000 for a in A}                          # Local DC demand capacity (ops/sec)
dR = {b: 1000 for b in B}                          # Regional DC demand capacity (ops/sec)
dC = {c: 5000 for c in C}                          # Core DC demand capacity (ops/sec)

# Transmission delays (seconds)
eps_LR = {}
for a in A:
    for b in B:
        eps_LR[a, b] = 0.008 + random.uniform(0.001, 0.005)

eps_RC = {}
for b in B:
    for c in C:
        eps_RC[b, c] = 0.010 + random.uniform(0.001, 0.005)

eps = 1e-6
M = 1e6

# === Start Interactive Loop ===
while True:
    num_SFRs = int(input("Enter number of SFRs (or -1 to quit): "))
    if num_SFRs == -1:
        print("Exiting the loop.")
        break
    else:
        print(f"\n🟢 Proceeding with optimization for {num_SFRs} SFRs...\n")

    # Define I for this iteration
    I = range(num_SFRs)

    # Initialize empty matrix
    matrix = [[0 for _ in range(num_params)] for _ in range(num_SFRs)]

    # === Case 1: num_SFRs ≤ max_num_SFRs ===
    if num_SFRs <= max_num_SFRs:
        print(f"✅ Case 1: {num_SFRs} ≤ {max_num_SFRs} → Use random base values")

        for j, param in enumerate(param_totals.keys()):
            total = param_totals[param]
            base = total / max_num_SFRs
            variation = base * var_per/100

            values = []
            i = 0
            while i < num_SFRs:
                val = random.uniform(base - variation, base + variation)
                values.append(val)
                i += 1
            for i in range(num_SFRs):
                matrix[i][j] = round(values[i], 2)

    # === Case 2: num_SFRs > max_num_SFRs ===
    elif num_SFRs > max_num_SFRs:
        print(f"✅ Case 2: {num_SFRs} > {max_num_SFRs} → Use uniform values")

        for j, param in enumerate(param_totals.keys()):
            total = param_totals[param]
            base = total / num_SFRs
            variation = base * var_per/100

            values = []
            i = 0
            while i < num_SFRs:
                val = random.uniform(base - variation, base + variation)
                values.append(val)
                i += 1
            for i in range(num_SFRs):
                matrix[i][j] = round(values[i], 2)

    # === Step 5: Fill fixed parameters ===
    for fixed_index, (param, value) in enumerate(fixed_param_value.items()):
        j = len(param_totals) + fixed_index
        for i in range(num_SFRs):
            matrix[i][j] = value

    # === Step 6: Print Matrix ===
    print("\nGenerated SFR Matrix (Each row = 1 SFR):\n")
    print("SFR_ID", " \t".join(param_names))
    for i in range(num_SFRs):
        row_str = f"{i+1}\t" + "\t".join(str(matrix[i][j]) for j in range(num_params))
        print(row_str)

    # === Step 7: Column-wise Averages ===
    print("\nAverage value of each parameter across all SFRs:")
    for j in range(num_params):
        col_sum = sum(matrix[i][j] for i in range(num_SFRs))
        avg = col_sum / num_SFRs
        print(f"{param_names[j]} average: {round(avg, 2)}")

    # === Step 8: Expected Target Averages ===
    print("\nExpected average of each parameter based on total value and SFR count:")
    for j, param in enumerate(param_totals.keys()):
        total = param_totals[param]
        expected_avg = total / (max_num_SFRs if num_SFRs <= max_num_SFRs else num_SFRs)
        print(f"{param} expected average: {round(expected_avg, 2)}")

    # === Step 9: Extract Parameters ===
    print("\n=== Step 3: Extract Parameters from Matrix ===")

    y_L = {i: matrix[i][0] for i in I}
    z_L = {i: matrix[i][1] for i in I}
    y_R = {i: matrix[i][2] for i in I}
    z_R = {i: matrix[i][3] for i in I}
    y_C = {i: matrix[i][4] for i in I}
    z_C = {i: matrix[i][5] for i in I}
    theta = {i: matrix[i][6] / 1000 for i in I}  # Convert to Gbps

    for i in I:
        print(f"SFR {i}: y_L={y_L[i]}, z_L={z_L[i]}, y_R={y_R[i]}, z_R={z_R[i]}, y_C={y_C[i]}, z_C={z_C[i]}, theta={theta[i]} Gbps")

    # Random RRH assignment
    rrh_assignment = {i: random.choice(list(K)) for i in I}

    # === Single-Path Optimization Model ===
    print("=== Running Single-Path Optimization ===")
    smdl = Model("SinglePath")
    alpha = smdl.binary_var_dict(((a, i) for a in A for i in I))
    beta = smdl.binary_var_dict(((b, i) for b in B for i in I))
    gamma = smdl.binary_var_dict(((c, i) for c in C for i in I))
    omega_ab = smdl.binary_var_dict(((i, a, b) for i in I for a in A for b in B))
    omega_bc = smdl.binary_var_dict(((i, b, c) for i in I for b in B for c in C))
    D_DU_inv = smdl.continuous_var_dict(I, name="D_DU_inv",lb=1e-6)
    D_CU_inv = smdl.continuous_var_dict(I, name="D_CU_inv",lb=1e-6)
    D_Core_inv = smdl.continuous_var_dict(I, name="D_Core_inv",lb=1e-6)

    # Constraints
    for a in A:
        smdl.add_constraints([
            smdl.sum(alpha[a, i] * y_L[i] for i in I) <= rho_L[a],
            smdl.sum(alpha[a, i] * z_L[i] for i in I) <= SL[a],
            smdl.sum(alpha[a, i] * theta[i] for i in I) <= dL[a]
        ])

    for b in B:
        smdl.add_constraints([
            smdl.sum(beta[b, i] * y_R[i] for i in I) <= rho_R[b],
            smdl.sum(beta[b, i] * z_R[i] for i in I) <= SR[b],
            smdl.sum(beta[b, i] * theta[i] for i in I) <= dR[b]
        ])

    for c in C:
        smdl.add_constraints([
            smdl.sum(gamma[c, i] * y_C[i] for i in I) <= rho_C[c],
            smdl.sum(gamma[c, i] * z_C[i] for i in I) <= SC[c],
            smdl.sum(gamma[c, i] * theta[i] for i in I) <= dC[c]
        ])

    for i in I:
        smdl.add_constraints([
            smdl.sum(alpha[a, i] for a in A) == 1,
            smdl.sum(beta[b, i] for b in B) == 1,
            smdl.sum(gamma[c, i] for c in C) == 1
        ])
        for a in A:
            for b in B:
                smdl.add_constraint(omega_ab[i, a, b] >= alpha[a, i] + beta[b, i] - 1)
        for b in B:
            for c in C:
                smdl.add_constraint(omega_bc[i, b, c] >= beta[b, i] + gamma[c, i] - 1)

        for a in A:
            smdl.add_constraint(D_DU_inv[i] <= rho_L[a] * FL - smdl.sum(alpha[a, j] * theta[j] for j in I) + (1 - alpha[a, i]) * M)
        for b in B:
            smdl.add_constraint(D_CU_inv[i] <= rho_R[b] * FR - smdl.sum(beta[b, j] * theta[j] for j in I) + (1 - beta[b, i]) * M)
        for c in C:
            smdl.add_constraint(D_Core_inv[i] <= rho_C[c] * FC - smdl.sum(gamma[c, j] * theta[j] for j in I) + (1 - gamma[c, i]) * M)

    smdl.minimize(smdl.sum(
        theta[i] * (
            smdl.sum(eps_LR[a, b] * omega_ab[i, a, b] for a in A for b in B) +
            smdl.sum(eps_RC[b, c] * omega_bc[i, b, c] for b in B for c in C)
        ) + D_DU_inv[i] + D_CU_inv[i] + D_Core_inv[i] for i in I))

    s_solution = smdl.solve()
    if s_solution:
        print(f"✅ Minimum Total Delay (Single-Path): {s_solution.objective_value:.6f} seconds")
    else:
        print("❌ No feasible solution in single-path model.")

    # === GBMD Algorithm 1 Implementation ===
    print("\n=== Starting GBMD Algorithm 1 ===")
    all_paths = [(a, b, c) for a in A for b in B for c in C]
    num_paths = len(all_paths)
    
    # Initialize phi matrix with correct dimensions
    phi = np.full((num_SFRs, num_paths), 1.0 / num_paths)
    
    delta = 0.005
    tolerance = 1e-4
    converged = False
    max_iter = 5
    iteration = 0

    def calc_delay_derivative(i, a, b, c):
        """Calculate the derivative of delay with respect to flow allocation φ"""
        # Processing delay components (seconds)
        proc_local = 1 / (rho_L[a] * FL + eps)
        proc_regional = 1 / (rho_R[b] * FR + eps)
        proc_core = 1 / (rho_C[c] * FC + eps)
        
        # Transmission delay components (seconds)
        trans_lr = eps_LR[a, b]
        trans_rc = eps_RC[b, c]
        
        # Total derivative (seconds)
        total_derivative = proc_local + proc_regional + proc_core + trans_lr + trans_rc
        return total_derivative

    # Store best and worst paths for each SFR to ensure diversity
    sfr_best_paths = {}
    sfr_worst_paths = {}

    print("=== Path Derivative Analysis for Each SFR ===")
    while not converged and iteration < max_iter:
        converged = True
        iteration += 1
        print(f"\n--- GBMD Iteration {iteration} ---")

        for i in I:
            gradients = []
            path_derivatives = {}
            
            for p_idx, (a, b, c) in enumerate(all_paths):
                derivative = calc_delay_derivative(i, a, b, c)
                gradients.append(derivative)
                path_derivatives[(a, b, c)] = derivative
            
            # Find best and worst paths for this SFR
            sorted_paths = sorted(path_derivatives.items(), key=lambda x: x[1])
            best_path = sorted_paths[0][0]
            worst_path = sorted_paths[-1][0]
            
            # Ensure diversity - if this path was already chosen, pick next best/worst
            if i in sfr_best_paths and sfr_best_paths[i] == best_path:
                for path, _ in sorted_paths[1:]:
                    if path not in sfr_best_paths.values():
                        best_path = path
                        break
            
            if i in sfr_worst_paths and sfr_worst_paths[i] == worst_path:
                for path, _ in reversed(sorted_paths[:-1]):
                    if path not in sfr_worst_paths.values():
                        worst_path = path
                        break
            
            sfr_best_paths[i] = best_path
            sfr_worst_paths[i] = worst_path
            
            print(f"SFR {i+1:2d}: Best Path {best_path} → ∂D/∂φ = {path_derivatives[best_path]:.6f} sec")
            print(f"        Worst Path {worst_path} → ∂D/∂φ = {path_derivatives[worst_path]:.6f} sec")
            
            # GBMD update
            p_max = np.argmax(gradients)
            q_min = np.argmin(gradients)
            
            if phi[i][p_max] > delta and gradients[p_max] > gradients[q_min]:
                phi[i][p_max] -= delta
                phi[i][q_min] += delta
                if abs(sum(phi[i]) - 1.0) <= tolerance:
                    converged = False

    print(f"\n=== Final Path Selection Summary ===")
    print("Best Paths (Minimum Delay Derivatives):")
    for i in I:
        path = sfr_best_paths[i]
        derivative = calc_delay_derivative(i, path[0], path[1], path[2])
        print(f"SFR {i+1:2d}: Path {path} → {derivative:.6f} seconds")

    print("\nWorst Paths (Maximum Delay Derivatives):")
    for i in I:
        path = sfr_worst_paths[i]
        derivative = calc_delay_derivative(i, path[0], path[1], path[2])
        print(f"SFR {i+1:2d}: Path {path} → {derivative:.6f} seconds")

    # === Final GBMD Delay Calculation ===
    total_gbmd_delay = 0.0
    for i in I:
        sfr_delay = 0.0
        for p_idx, (a, b, c) in enumerate(all_paths):
            path_delay = theta[i] * phi[i][p_idx] * calc_delay_derivative(i, a, b, c)
            sfr_delay += path_delay
        total_gbmd_delay += sfr_delay

    print(f"\n=== Final Results ===")
    print(f"✅ Total GBMD Delay: {total_gbmd_delay:.6f} seconds")
    print(f"📊 Average Delay per SFR: {total_gbmd_delay/num_SFRs:.6f} seconds")
    print(f"🔄 GBMD Iterations: {iteration}")
    print(f"📈 Delay Components:")
    print(f"   - Processing delays: Local/Regional/Core DC processing")
    print(f"   - Transmission delays: Local-Regional + Regional-Core links")
    print(f"   - Units: All delays measured in seconds")