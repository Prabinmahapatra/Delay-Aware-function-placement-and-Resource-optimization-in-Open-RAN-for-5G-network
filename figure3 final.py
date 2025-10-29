# Dynamic O-RAN CNF Placement Optimization
# Configurable number of SFRs for flexible testing with multi-factor scaling
#graph but test word used
from docplex.mp.model import Model
import numpy as np
import random
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)

# === CONFIGURATION SECTION ===
# Change this value to test different numbers of SFRs
num_SFRs = 3  # <<< CHANGE THIS VALUE AS NEEDED >>>

# Multi-factor flag: 0 = no multiplication, 1 = enable 5 test cases
multi_fact = 1  # <<< CHANGE THIS VALUE: 0 or 1 >>>

# Other configuration parameters
max_num_SFRs = 18
num_local_DC = 4
num_regional_DC = 4
num_core_DC = 1
num_RRH = 6
var_per = 10

# Base parameter totals
base_param_totals = {
    "yil": 1000,
    "zil": 2000,
    "yir": 5000,
    "zir": 3000,
    "yic": 8000,
    "zic": 4000,
}

# Base DC capacities
base_rho_L = 1000
base_rho_R = 5000
base_rho_C = 8000

fixed_param_value = {'theta': 300}
param_names = list(base_param_totals.keys()) + list(fixed_param_value.keys())
num_params = len(param_names)

# Define test cases based on multi_fact flag
if multi_fact == 1:
    test_cases = [
        {"name": "Case 1: No scaling (1.0x)", "total_mult": 1.0, "rho_mult": 1.0},
        {"name": "Case 2: Total scaled 1.2x", "total_mult": 1.2, "rho_mult": 1.2},
        {"name": "Case 3: Total scaled 1.5x", "total_mult": 1.5, "rho_mult": 1.5},
        {"name": "Case 4: Rho scaled 1.2x (avg unchanged)", "total_mult": 1.0, "rho_mult": 1.2},
        {"name": "Case 5: Rho scaled 1.5x (avg unchanged)", "total_mult": 1.0, "rho_mult": 1.5},
    ]
else:
    test_cases = [
        {"name": "Single Case: No scaling", "total_mult": 1.0, "rho_mult": 1.0},
    ]

print(f"\n{'='*80}")
print(f" Processing {num_SFRs} SFRs with multi_fact = {multi_fact}")
print(f" Total test cases: {len(test_cases)}")
print(f"{'='*80}")

# Store results for all test cases
all_results = []

for case_idx, case in enumerate(test_cases):
    print(f"\n{'='*60}")
    print(f" {case['name']}")
    print(f"{'='*60}")
    
    # Apply scaling factors
    param_totals = {k: v * case["total_mult"] for k, v in base_param_totals.items()}
    rho_L = {a: base_rho_L * case["rho_mult"] for a in range(num_local_DC)}
    rho_R = {b: base_rho_R * case["rho_mult"] for b in range(num_regional_DC)}
    rho_C = {c: base_rho_C * case["rho_mult"] for c in range(num_core_DC)}
    
    print(f" Total multiplier: {case['total_mult']}")
    print(f" Rho multiplier: {case['rho_mult']}")
    print(f" Scaled totals: {param_totals}")
    print(f" Scaled rho_L: {rho_L[0]}, rho_R: {rho_R[0]}, rho_C: {rho_C[0]}")

    # Initialize empty matrix
    matrix = [[0 for _ in range(num_params)] for _ in range(num_SFRs)]

    # === Case 1: num_SFRs ≤ max_num_SFRs ===
    if num_SFRs <= max_num_SFRs:
        print(f" Case 1: {num_SFRs} ≤ {max_num_SFRs} → Use random base values")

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
        print(f" Case 2: {num_SFRs} > {max_num_SFRs} → Use uniform values")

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

    # === Fill fixed parameters ===
    for fixed_index, (param, value) in enumerate(fixed_param_value.items()):
        j = len(param_totals) + fixed_index
        for i in range(num_SFRs):
            matrix[i][j] = value

    # === Print Matrix ===
    print("\nGenerated SFR Matrix (Each row = 1 SFR):\n")
    print("SFR_ID", " \t".join(param_names))
    for i in range(num_SFRs):
        row_str = f"{i+1}\t" + "\t".join(str(matrix[i][j]) for j in range(num_params))
        print(row_str)

    # === Column-wise Averages ===
    print("\nAverage value of each parameter across all SFRs:")
    for j in range(num_params):
        col_sum = sum(matrix[i][j] for i in range(num_SFRs))
        avg = col_sum / num_SFRs
        print(f"{param_names[j]} average: {round(avg, 2)}")

    # === Expected Target Averages ===
    print("\nExpected average of each parameter based on total value and SFR count:")
    for j, param in enumerate(param_totals.keys()):
        total = param_totals[param]
        if num_SFRs <= max_num_SFRs:
            expected_avg = total / max_num_SFRs
        else:
            expected_avg = total / num_SFRs
        print(f"{param} expected average: {round(expected_avg, 2)}")

    # === OPTIMIZATION SECTION ===

    # === Define Set Sizes ===
    I = range(num_SFRs)
    A = range(num_local_DC)
    B = range(num_regional_DC)
    C = range(num_core_DC)
    K = range(num_RRH)  # RRH set

    print("\n=== Step 1: RRH Assignment ===")
    Gamma = {k: 1 for k in K}  # RRH capacities
    rrh_assignment = {i: i % num_RRH for i in I}  # Distribute evenly
    for i in I:
        print(f"SFR {i} assigned to RRH {rrh_assignment[i]}")

    # === Compute and Print Column-wise Averages ===
    print("\n Column-wise Averages of Parameters:")
    averages = []
    for j in range(len(param_names)):
        avg = round(sum(matrix[i][j] for i in range(num_SFRs)) / num_SFRs, 2)
        averages.append(avg)

    for param, avg in zip(param_names, averages):
        print(f"Average {param}: {avg}")

    print("\n=== Step 2: Extract Parameters from Matrix ===")
    y_L = {i: matrix[i][0] for i in I}
    z_L = {i: matrix[i][1] for i in I}
    y_R = {i: matrix[i][2] for i in I}
    z_R = {i: matrix[i][3] for i in I}
    y_C = {i: matrix[i][4] for i in I}
    z_C = {i: matrix[i][5] for i in I}
    theta = {i: matrix[i][6] / 1000 for i in I}  # Convert to Gbps
    for i in I:
        print(f"SFR {i}: y_L={y_L[i]}, z_L={z_L[i]}, y_R={y_R[i]}, z_R={z_R[i]}, y_C={y_C[i]}, z_C={z_C[i]}, theta={theta[i]} Gbps")

    print("\n=== Step 3: Define Resource Capacities ===")
    # Use scaled rho values, keep other capacities unchanged
    SL = {a: 2000000 for a in A}
    dL = {a: 1000 for a in A}
    SR = {b: 3000000 for b in B}
    dR = {b: 1000 for b in B}
    SC = {c: 4000000 for c in C}
    dC = {c: 5000 for c in C}
    
    print(f"Resource capacities:")
    print(f"Local DC: rho_L={rho_L[0]}, SL={SL[0]}, dL={dL[0]}")
    print(f"Regional DC: rho_R={rho_R[0]}, SR={SR[0]}, dR={dR[0]}")
    print(f"Core DC: rho_C={rho_C[0]}, SC={SC[0]}, dC={dC[0]}")

    FL = FR = FC = 1.0
    M = 1000000

    eps_LR = {(a, b): 0.0005 for a in A for b in B}
    eps_RC = {(b, c): 0.0007 for b in B for c in C}

    print("\n=== Step 4: Define Optimization Model ===")
    mdl = Model(name=f"SinglePath_ORAN_Case_{case_idx+1}")

    alpha = mdl.binary_var_dict(((a, i) for a in A for i in I), name="alpha")
    beta = mdl.binary_var_dict(((b, i) for b in B for i in I), name="beta")
    gamma = mdl.binary_var_dict(((c, i) for c in C for i in I), name="gamma")

    omega_ab = mdl.binary_var_dict(((i, a, b) for i in I for a in A for b in B), name="omega_ab")
    omega_bc = mdl.binary_var_dict(((i, b, c) for i in I for b in B for c in C), name="omega_bc")

    D_DU_inv = mdl.continuous_var_dict(I, name="D_DU_inv")
    D_CU_inv = mdl.continuous_var_dict(I, name="D_CU_inv")
    D_Core_inv = mdl.continuous_var_dict(I, name="D_Core_inv")

    print("\n=== Step 5: Add Constraints ===")
    for k in K:
        print(f"Checking RRH {k}: Total load <= {Gamma[k]} Gbps")
        mdl.add_constraint(mdl.sum(theta[i] for i in I if rrh_assignment[i] == k) <= Gamma[k])

    for a in A:
        mdl.add_constraint(mdl.sum(alpha[a, i] * y_L[i] for i in I) <= rho_L[a])
        mdl.add_constraint(mdl.sum(alpha[a, i] * z_L[i] for i in I) <= SL[a])
        mdl.add_constraint(mdl.sum(alpha[a, i] * theta[i] for i in I) <= dL[a])

    for b in B:
        mdl.add_constraint(mdl.sum(beta[b, i] * y_R[i] for i in I) <= rho_R[b])
        mdl.add_constraint(mdl.sum(beta[b, i] * z_R[i] for i in I) <= SR[b])
        mdl.add_constraint(mdl.sum(beta[b, i] * theta[i] for i in I) <= dR[b])

    for c in C:
        mdl.add_constraint(mdl.sum(gamma[c, i] * y_C[i] for i in I) <= rho_C[c])
        mdl.add_constraint(mdl.sum(gamma[c, i] * z_C[i] for i in I) <= SC[c])
        mdl.add_constraint(mdl.sum(gamma[c, i] * theta[i] for i in I) <= dC[c])

    for i in I:
        mdl.add_constraint(mdl.sum(alpha[a, i] for a in A) == 1)
        mdl.add_constraint(mdl.sum(beta[b, i] for b in B) == 1)
        mdl.add_constraint(mdl.sum(gamma[c, i] for c in C) == 1)

    for i in I:
        for a in A:
            for b in B:
                mdl.add_constraint(omega_ab[i, a, b] >= alpha[a, i] + beta[b, i] - 1)
        for b in B:
            for c in C:
                mdl.add_constraint(omega_bc[i, b, c] >= beta[b, i] + gamma[c, i] - 1)

    for i in I:
        for a in A:
            mdl.add_constraint(D_DU_inv[i] <= rho_L[a] * FL - mdl.sum(alpha[a, j] * theta[j] for j in I) + (1 - alpha[a, i]) * M)
        for b in B:
            mdl.add_constraint(D_CU_inv[i] <= rho_R[b] * FR - mdl.sum(beta[b, j] * theta[j] for j in I) + (1 - beta[b, i]) * M)
        for c in C:
            mdl.add_constraint(D_Core_inv[i] <= rho_C[c] * FC - mdl.sum(gamma[c, j] * theta[j] for j in I) + (1 - gamma[c, i]) * M)

    print("\n All constraints added.")

    for i in I:
        mdl.add_constraint(D_DU_inv[i] >= 1e-6)
        mdl.add_constraint(D_CU_inv[i] >= 1e-6)
        mdl.add_constraint(D_Core_inv[i] >= 1e-6)

    # === Save Constraints to File ===
    constraints_path = r"C:\Users\panda\Downloads\constraints_output_SFR_case_{case_idx+1}.txt"

    # Save the constraints and their expressions
    with open(constraints_path, "w") as file:
        file.write(f"Constraints for {num_SFRs} SFRs - {case['name']}:\n\n")
        file.write(f"Scaling factors: Total={case['total_mult']}, Rho={case['rho_mult']}\n\n")
        for i, constraint in enumerate(mdl.iter_constraints(), 1):
            file.write(f"Constraint {i}: {constraint}\n")

    print(f" Constraints saved to: {constraints_path}")

    print("\n=== Step 6: Set Objective Function ===")
    objective = mdl.sum(
        theta[i] * (
            mdl.sum(eps_LR[a, b] * omega_ab[i, a, b] for a in A for b in B) +
            mdl.sum(eps_RC[b, c] * omega_bc[i, b, c] for b in B for c in C)
        ) + D_DU_inv[i] + D_CU_inv[i] + D_Core_inv[i]
        for i in I
    )
    mdl.minimize(objective)
    print(" Objective function defined.")

    print("\n=== Step 7: Solve the Model ===")
    solution = mdl.solve(log_output=True)

    case_result = {
        "case_name": case["name"],
        "total_mult": case["total_mult"],
        "rho_mult": case["rho_mult"],
        "feasible": solution is not None,
        "objective_value": solution.objective_value if solution else None
    }

    if solution:
        print(f"\n ✓ Optimal Solution Found for {case['name']}!")
        print(f"Total Delay Objective Value: {round(solution.objective_value, 6)}")
        
        # Store detailed solution info
        case_result["solution_details"] = {
            "alpha_values": {(a, i): alpha[a, i].solution_value for a in A for i in I},
            "beta_values": {(b, i): beta[b, i].solution_value for b in B for i in I},
            "gamma_values": {(c, i): gamma[c, i].solution_value for c in C for i in I},
            "D_DU_inv": {i: D_DU_inv[i].solution_value for i in I},
            "D_CU_inv": {i: D_CU_inv[i].solution_value for i in I},
            "D_Core_inv": {i: D_Core_inv[i].solution_value for i in I}
        }

        print("\n===  Full Breakdown for First SFR ===")
        sfr_id = 0  # First SFR

        print(f"\n▶ Breakdown for SFR {sfr_id}:\n")

        # Parameters from matrix
        print(f"theta = {theta[sfr_id]} Gbps")
        print(f"y_L = {y_L[sfr_id]}, z_L = {z_L[sfr_id]}")
        print(f"y_R = {y_R[sfr_id]}, z_R = {z_R[sfr_id]}")
        print(f"y_C = {y_C[sfr_id]}, z_C = {z_C[sfr_id]}")

        # DC assignments
        a_assigned = [a for a in A if alpha[a, sfr_id].solution_value > 0.5][0]
        b_assigned = [b for b in B if beta[b, sfr_id].solution_value > 0.5][0]
        c_assigned = [c for c in C if gamma[c, sfr_id].solution_value > 0.5][0]

        print(f"Assigned Local DC: {a_assigned}")
        print(f"Assigned Regional DC: {b_assigned}")
        print(f"Assigned Core DC: {c_assigned}")

        # Transmission delay
        eps_lr = eps_LR[a_assigned, b_assigned]
        eps_rc = eps_RC[b_assigned, c_assigned]
        trans_delay = theta[sfr_id] * (eps_lr + eps_rc)
        print(f"\n🔹 Transmission Delay Calculation:")
        print(f"  eps_LR = {eps_lr}, eps_RC = {eps_rc}")
        print(f"  Transmission Delay = theta × (eps_LR + eps_RC)")
        print(f"                      = {theta[sfr_id]:.3f} × ({eps_lr:.3f} + {eps_rc:.3f}) = {trans_delay:.6f} ms")

        # Processing delays
        du_inv = D_DU_inv[sfr_id].solution_value
        cu_inv = D_CU_inv[sfr_id].solution_value
        core_inv = D_Core_inv[sfr_id].solution_value

        du_proc = 1 / du_inv if du_inv > 0 else float('inf')
        cu_proc = 1 / cu_inv if cu_inv > 0 else float('inf')
        core_proc = 1 / core_inv if core_inv > 0 else float('inf')

        print(f"\n🔹 Processing Delays:")
        print(f"  DU inverse delay   = {du_inv:.6f} → Delay = {du_proc:.3f} ms")
        print(f"  CU inverse delay   = {cu_inv:.6f} → Delay = {cu_proc:.3f} ms")
        print(f"  Core inverse delay = {core_inv:.6f} → Delay = {core_proc:.3f} ms")

        # Total delay
        total_delay = trans_delay + du_inv + cu_inv + core_inv
        print(f"\n Total Delay = Transmission + DU_inv + CU_inv + Core_inv")
        print(f"              = {trans_delay:.6f} + {du_inv:.6f} + {cu_inv:.6f} + {core_inv:.6f}")
        print(f"              = {total_delay:.6f} ms")

        # Resource check at DCs
        print(f"\n Resource Usage:")
        print(f"  Local DC-{a_assigned}: rho = {y_L[sfr_id]}, storage = {z_L[sfr_id]}, delay = {theta[sfr_id]}")
        print(f"  Regional DC-{b_assigned}: rho = {y_R[sfr_id]}, storage = {z_R[sfr_id]}, delay = {theta[sfr_id]}")
        print(f"  Core DC-{c_assigned}: rho = {y_C[sfr_id]}, storage = {z_C[sfr_id]}, delay = {theta[sfr_id]}")

    else:
        print(f"\n ✗ No feasible solution found for {case['name']}.")

    all_results.append(case_result)
    print(f"\n Optimization completed for {case['name']}!")

# === SUMMARY OF ALL RESULTS ===
print(f"\n{'='*80}")
print(f" SUMMARY OF ALL TEST CASES")
print(f"{'='*80}")

print(f"\nResults for {num_SFRs} SFRs:")
print(f"{'Case':<40} {'Total Mult':<12} {'Rho Mult':<10} {'Feasible':<10} {'Objective':<15}")
print("-" * 90)

for result in all_results:
    feasible_str = "✓ Yes" if result["feasible"] else "✗ No"
    obj_str = f"{result['objective_value']:.6f}" if result["objective_value"] is not None else "N/A"
    print(f"{result['case_name']:<40} {result['total_mult']:<12} {result['rho_mult']:<10} {feasible_str:<10} {obj_str:<15}")

print(f"\n{'='*80}")
print(f" Multi-factor testing completed!")
print(f" Change 'multi_fact' to 0 to run single case, or 1 to run all 5 cases")
print(f" Change 'num_SFRs' to test different numbers of SFRs")
print(f"{'='*80}")

# === SFR VARIATION ANALYSIS ===
print(f"\n{'='*80}")
print(f" STARTING SFR VARIATION ANALYSIS (3 to 7 SFRs)")
print(f"{'='*80}")

# Store results for SFR variation analysis
sfr_variation_results = []

# Test SFRs from 3 to 7
sfr_range = range(3, 8)  # 3, 4, 5, 6, 7

for test_sfr in sfr_range:
    print(f"\n{'='*60}")
    print(f" TESTING WITH {test_sfr} SFRs")
    print(f"{'='*60}")
    
    # Use the same scaling as Case 1 (no scaling)
    test_param_totals = {k: v * 1.0 for k, v in base_param_totals.items()}
    test_rho_L = {a: base_rho_L * 1.0 for a in range(num_local_DC)}
    test_rho_R = {b: base_rho_R * 1.0 for b in range(num_regional_DC)}
    test_rho_C = {c: base_rho_C * 1.0 for c in range(num_core_DC)}
    
    # Initialize matrix for this SFR count
    test_matrix = [[0 for _ in range(num_params)] for _ in range(test_sfr)]
    
    # Generate parameters based on the same logic as before
    if test_sfr <= max_num_SFRs:
        for j, param in enumerate(test_param_totals.keys()):
            total = test_param_totals[param]
            base = total / max_num_SFRs
            variation = base * var_per/100
            
            values = []
            for i in range(test_sfr):
                val = random.uniform(base - variation, base + variation)
                values.append(val)
            for i in range(test_sfr):
                test_matrix[i][j] = round(values[i], 2)
    else:
        for j, param in enumerate(test_param_totals.keys()):
            total = test_param_totals[param]
            base = total / test_sfr
            variation = base * var_per/100
            
            values = []
            for i in range(test_sfr):
                val = random.uniform(base - variation, base + variation)
                values.append(val)
            for i in range(test_sfr):
                test_matrix[i][j] = round(values[i], 2)
    
    # Fill fixed parameters
    for fixed_index, (param, value) in enumerate(fixed_param_value.items()):
        j = len(test_param_totals) + fixed_index
        for i in range(test_sfr):
            test_matrix[i][j] = value
    
    # Define sets for this test
    test_I = range(test_sfr)
    test_A = range(num_local_DC)
    test_B = range(num_regional_DC)
    test_C = range(num_core_DC)
    test_K = range(num_RRH)
    
    # RRH assignment
    test_rrh_assignment = {i: i % num_RRH for i in test_I}
    
    # Extract parameters
    test_y_L = {i: test_matrix[i][0] for i in test_I}
    test_z_L = {i: test_matrix[i][1] for i in test_I}
    test_y_R = {i: test_matrix[i][2] for i in test_I}
    test_z_R = {i: test_matrix[i][3] for i in test_I}
    test_y_C = {i: test_matrix[i][4] for i in test_I}
    test_z_C = {i: test_matrix[i][5] for i in test_I}
    test_theta = {i: test_matrix[i][6] / 1000 for i in test_I}
    
    # Create optimization model
    test_mdl = Model(name=f"SFR_Variation_Test_{test_sfr}")
    
    # Decision variables
    test_alpha = test_mdl.binary_var_dict(((a, i) for a in test_A for i in test_I), name="alpha")
    test_beta = test_mdl.binary_var_dict(((b, i) for b in test_B for i in test_I), name="beta")
    test_gamma = test_mdl.binary_var_dict(((c, i) for c in test_C for i in test_I), name="gamma")
    
    test_omega_ab = test_mdl.binary_var_dict(((i, a, b) for i in test_I for a in test_A for b in test_B), name="omega_ab")
    test_omega_bc = test_mdl.binary_var_dict(((i, b, c) for i in test_I for b in test_B for c in test_C), name="omega_bc")
    
    test_D_DU_inv = test_mdl.continuous_var_dict(test_I, name="D_DU_inv")
    test_D_CU_inv = test_mdl.continuous_var_dict(test_I, name="D_CU_inv")
    test_D_Core_inv = test_mdl.continuous_var_dict(test_I, name="D_Core_inv")
    
    # Add constraints
    for k in test_K:
        test_mdl.add_constraint(test_mdl.sum(test_theta[i] for i in test_I if test_rrh_assignment[i] == k) <= Gamma[k])
    
    for a in test_A:
        test_mdl.add_constraint(test_mdl.sum(test_alpha[a, i] * test_y_L[i] for i in test_I) <= test_rho_L[a])
        test_mdl.add_constraint(test_mdl.sum(test_alpha[a, i] * test_z_L[i] for i in test_I) <= SL[a])
        test_mdl.add_constraint(test_mdl.sum(test_alpha[a, i] * test_theta[i] for i in test_I) <= dL[a])
    
    for b in test_B:
        test_mdl.add_constraint(test_mdl.sum(test_beta[b, i] * test_y_R[i] for i in test_I) <= test_rho_R[b])
        test_mdl.add_constraint(test_mdl.sum(test_beta[b, i] * test_z_R[i] for i in test_I) <= SR[b])
        test_mdl.add_constraint(test_mdl.sum(test_beta[b, i] * test_theta[i] for i in test_I) <= dR[b])
    
    for c in test_C:
        test_mdl.add_constraint(test_mdl.sum(test_gamma[c, i] * test_y_C[i] for i in test_I) <= test_rho_C[c])
        test_mdl.add_constraint(test_mdl.sum(test_gamma[c, i] * test_z_C[i] for i in test_I) <= SC[c])
        test_mdl.add_constraint(test_mdl.sum(test_gamma[c, i] * test_theta[i] for i in test_I) <= dC[c])
    
    for i in test_I:
        test_mdl.add_constraint(test_mdl.sum(test_alpha[a, i] for a in test_A) == 1)
        test_mdl.add_constraint(test_mdl.sum(test_beta[b, i] for b in test_B) == 1)
        test_mdl.add_constraint(test_mdl.sum(test_gamma[c, i] for c in test_C) == 1)
    
    for i in test_I:
        for a in test_A:
            for b in test_B:
                test_mdl.add_constraint(test_omega_ab[i, a, b] >= test_alpha[a, i] + test_beta[b, i] - 1)
        for b in test_B:
            for c in test_C:
                test_mdl.add_constraint(test_omega_bc[i, b, c] >= test_beta[b, i] + test_gamma[c, i] - 1)
    
    for i in test_I:
        for a in test_A:
            test_mdl.add_constraint(test_D_DU_inv[i] <= test_rho_L[a] * FL - test_mdl.sum(test_alpha[a, j] * test_theta[j] for j in test_I) + (1 - test_alpha[a, i]) * M)
        for b in test_B:
            test_mdl.add_constraint(test_D_CU_inv[i] <= test_rho_R[b] * FR - test_mdl.sum(test_beta[b, j] * test_theta[j] for j in test_I) + (1 - test_beta[b, i]) * M)
        for c in test_C:
            test_mdl.add_constraint(test_D_Core_inv[i] <= test_rho_C[c] * FC - test_mdl.sum(test_gamma[c, j] * test_theta[j] for j in test_I) + (1 - test_gamma[c, i]) * M)
    
    for i in test_I:
        test_mdl.add_constraint(test_D_DU_inv[i] >= 1e-6)
        test_mdl.add_constraint(test_D_CU_inv[i] >= 1e-6)
        test_mdl.add_constraint(test_D_Core_inv[i] >= 1e-6)
    
    # Set objective
    test_objective = test_mdl.sum(
        test_theta[i] * (
            test_mdl.sum(eps_LR[a, b] * test_omega_ab[i, a, b] for a in test_A for b in test_B) +
            test_mdl.sum(eps_RC[b, c] * test_omega_bc[i, b, c] for b in test_B for c in test_C)
        ) + test_D_DU_inv[i] + test_D_CU_inv[i] + test_D_Core_inv[i]
        for i in test_I
    )
    test_mdl.minimize(test_objective)
    
    # Solve
    test_solution = test_mdl.solve(log_output=False)
    
    if test_solution:
        total_delay = test_solution.objective_value
        print(f"✓ SFR={test_sfr}: Total Delay = {total_delay:.6f} ms")
        sfr_variation_results.append({
            "num_sfrs": test_sfr,
            "total_delay": total_delay,
            "feasible": True
        })
    else:
        print(f"✗ SFR={test_sfr}: No feasible solution")
        sfr_variation_results.append({
            "num_sfrs": test_sfr,
            "total_delay": None,
            "feasible": False
        })

# === SAVE RESULTS TO FILE ===
results_file = "sfr_variation_results.txt"
with open(results_file, "w") as f:
    f.write("SFR Variation Analysis Results\n")
    f.write("=" * 50 + "\n\n")
    f.write("Number of SFRs\tTotal Delay (ms)\tFeasible\n")
    f.write("-" * 50 + "\n")
    
    for result in sfr_variation_results:
        delay_str = f"{result['total_delay']:.6f}" if result['total_delay'] is not None else "N/A"
        feasible_str = "Yes" if result['feasible'] else "No"
        f.write(f"{result['num_sfrs']}\t\t{delay_str}\t\t{feasible_str}\n")

print(f"\nResults saved to: {results_file}")

# === GENERATE GRAPH ===
feasible_results = [r for r in sfr_variation_results if r['feasible']]

if feasible_results:
    sfr_values = [r['num_sfrs'] for r in feasible_results]
    delay_values = [r['total_delay'] for r in feasible_results]
    
    plt.figure(figsize=(10, 6))
    plt.plot(sfr_values, delay_values, 'b-o', linewidth=2, markersize=8)
    plt.xlabel('Number of SFRs', fontsize=12)
    plt.ylabel('Total Delay (ms)', fontsize=12)
    plt.title('Total Delay vs Number of SFRs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(sfr_values)
    
    # Add value labels on points
    for i, (sfr, delay) in enumerate(zip(sfr_values, delay_values)):
        plt.annotate(f'{delay:.4f}', (sfr, delay), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontsize=10)
    
    plt.tight_layout()
    graph_file = "sfr_delay_graph.png"
    plt.savefig(graph_file, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Graph saved as: {graph_file}")
    
    print(f"\n{'='*60}")
    print(f" SFR VARIATION ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"{'SFR Count':<10} {'Total Delay (ms)':<15} {'Feasible':<10}")
    print("-" * 40)
    for result in sfr_variation_results:
        delay_str = f"{result['total_delay']:.6f}" if result['total_delay'] is not None else "N/A"
        feasible_str = "✓ Yes" if result['feasible'] else "✗ No"
        print(f"{result['num_sfrs']:<10} {delay_str:<15} {feasible_str:<10}")
else:
    print("No feasible solutions found for graph generation.")

print(f"\n{'='*80}")
print(f" COMPLETE ANALYSIS FINISHED!")
print(f"{'='*80}")