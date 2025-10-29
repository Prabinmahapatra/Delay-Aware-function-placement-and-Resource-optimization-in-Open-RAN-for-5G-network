# Dynamic O-RAN CNF Placement Optimization
# Multi-SFR Testing with Individual Folders for Each SFR Count
# Enhanced with objective equation and value saving
from docplex.mp.model import Model
import numpy as np
import random
import matplotlib.pyplot as plt
import os

np.random.seed(42)
random.seed(42)

# === CONFIGURATION SECTION ===
# List of SFR counts to test - ADD MORE VALUES AS NEEDED
SFR_counts_to_test = [3, 5, 7, 10, 15, 18]  # <<< MODIFY THIS LIST >>>

# Multi-factor flag: 0 = no multiplication, 1 = enable 5 test cases
multi_fact = 1  # <<< CHANGE THIS VALUE: 0 or 1 >>>

# Other configuration parameters
max_num_SFRs = 18
num_local_DC = 4
num_regional_DC = 4
num_core_DC = 1
num_RRH = 6
var_per = 10

# Base output directory
base_output_dir = r"C:\Users\panda\Downloads\ORAN_Results"
if not os.path.exists(base_output_dir):
    os.makedirs(base_output_dir)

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
print(f" MULTI-SFR OPTIMIZATION TESTING")
print(f" SFR counts to test: {SFR_counts_to_test}")
print(f" Multi-factor mode: {multi_fact}")
print(f" Test cases per SFR count: {len(test_cases)}")
print(f"{'='*80}")

# Store all results across all SFR counts
all_sfr_results = {}

# === MAIN LOOP: Process each SFR count ===
for num_SFRs in SFR_counts_to_test:
    print(f"\n{'='*100}")
    print(f" PROCESSING SFR COUNT: {num_SFRs}")
    print(f"{'='*100}")
    
    # Create individual folder for this SFR count
    sfr_output_dir = os.path.join(base_output_dir, r"SFR_{num_SFRs}_Results")
    if not os.path.exists(sfr_output_dir):
        os.makedirs(sfr_output_dir)
    
    print(f" Output directory: {sfr_output_dir}")
    
    # Store results for all test cases for this SFR count
    sfr_results = []
    
    # === LOOP: Process each test case for current SFR count ===
    for case_idx, case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f" SFR Count: {num_SFRs} | {case['name']}")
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
            print(f" Case 1: {num_SFRs} ≤ {max_num_SFRs} ")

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
            print(f" Case 2: {num_SFRs} > {max_num_SFRs} ")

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
        print(f"\nGenerated SFR Matrix for {num_SFRs} SFRs (Each row = 1 SFR):\n")
        print("SFR_ID", " \t".join(param_names))
        for i in range(num_SFRs):
            row_str = f"{i+1}\t" + "\t".join(str(matrix[i][j]) for j in range(num_params))
            print(row_str)

        # === Save Matrix to File ===
        matrix_path = os.path.join(sfr_output_dir, r"matrix_SFR_{num_SFRs}_case_{case_idx+1}.txt")
        with open(matrix_path, "w", encoding='utf-8') as file:
            file.write(f"SFR Matrix for {num_SFRs} SFRs - {case['name']}\n")
            file.write(f"Scaling factors: Total={case['total_mult']}, Rho={case['rho_mult']}\n\n")
            file.write("SFR_ID\t" + "\t".join(param_names) + "\n")
            for i in range(num_SFRs):
                row_str = f"{i+1}\t" + "\t".join(str(matrix[i][j]) for j in range(num_params))
                file.write(row_str + "\n")

        # === Column-wise Averages ===
        print(f"\nAverage value of each parameter across all {num_SFRs} SFRs:")
        for j in range(num_params):
            col_sum = sum(matrix[i][j] for i in range(num_SFRs))
            avg = col_sum / num_SFRs
            print(f"{param_names[j]} average: {round(avg, 2)}")

        # === Expected Target Averages ===
        print(f"\nExpected average of each parameter based on total value and SFR count:")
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

        print(f"\n=== Step 1: RRH Assignment for {num_SFRs} SFRs ===")
        Gamma = {k: 1 for k in K}  # RRH capacities
        rrh_assignment = {i: i % num_RRH for i in I}  # Distribute evenly
        for i in I:
            print(f"SFR {i} assigned to RRH {rrh_assignment[i]}")

        # === Compute and Print Column-wise Averages ===
        print(f"\n Column-wise Averages of Parameters for {num_SFRs} SFRs:")
        averages = []
        for j in range(len(param_names)):
            avg = round(sum(matrix[i][j] for i in range(num_SFRs)) / num_SFRs, 2)
            averages.append(avg)

        for param, avg in zip(param_names, averages):
            print(f"Average {param}: {avg}")

        print(f"\n=== Step 2: Extract Parameters from Matrix for {num_SFRs} SFRs ===")
        y_L = {i: matrix[i][0] for i in I}
        z_L = {i: matrix[i][1] for i in I}
        y_R = {i: matrix[i][2] for i in I}
        z_R = {i: matrix[i][3] for i in I}
        y_C = {i: matrix[i][4] for i in I}
        z_C = {i: matrix[i][5] for i in I}
        theta = {i: matrix[i][6] / 1000 for i in I}  # Convert to Gbps
        for i in I:
            print(f"SFR {i}: y_L={y_L[i]}, z_L={z_L[i]}, y_R={y_R[i]}, z_R={z_R[i]}, y_C={y_C[i]}, z_C={z_C[i]}, theta={theta[i]} Gbps")

        print(f"\n=== Step 3: Define Resource Capacities for {num_SFRs} SFRs ===")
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

        print(f"\n=== Step 4: Define Optimization Model for {num_SFRs} SFRs ===")
        mdl = Model(name=f"SinglePath_ORAN_SFR_{num_SFRs}_Case_{case_idx+1}")

        alpha = mdl.binary_var_dict(((a, i) for a in A for i in I), name="alpha")
        beta = mdl.binary_var_dict(((b, i) for b in B for i in I), name="beta")
        gamma = mdl.binary_var_dict(((c, i) for c in C for i in I), name="gamma")

        omega_ab = mdl.binary_var_dict(((i, a, b) for i in I for a in A for b in B), name="omega_ab")
        omega_bc = mdl.binary_var_dict(((i, b, c) for i in I for b in B for c in C), name="omega_bc")

        D_DU_inv = mdl.continuous_var_dict(I, name="D_DU_inv")
        D_CU_inv = mdl.continuous_var_dict(I, name="D_CU_inv")
        D_Core_inv = mdl.continuous_var_dict(I, name="D_Core_inv")

        print(f"\n=== Step 5: Add Constraints for {num_SFRs} SFRs ===")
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

        print(f"\n All constraints added for {num_SFRs} SFRs.")

        for i in I:
            mdl.add_constraint(D_DU_inv[i] >= 1e-6)
            mdl.add_constraint(D_CU_inv[i] >= 1e-6)
            mdl.add_constraint(D_Core_inv[i] >= 1e-6)

        # === Save Constraints to File ===
        constraints_path = os.path.join(sfr_output_dir, r"constraints_SFR_{num_SFRs}_case_{case_idx+1}.txt")

        # Save the constraints and their expressions
        with open(constraints_path, "w", encoding='utf-8') as file:
            file.write(f"Constraints for {num_SFRs} SFRs - {case['name']}:\n\n")
            file.write(f"Scaling factors: Total={case['total_mult']}, Rho={case['rho_mult']}\n\n")
            for i, constraint in enumerate(mdl.iter_constraints(), 1):
                file.write(f"Constraint {i}: {constraint}\n")

        print(f" Constraints saved to: {constraints_path}")

        print(f"\n=== Step 6: Set Objective Function for {num_SFRs} SFRs ===")
        objective = mdl.sum(
            theta[i] * (
                mdl.sum(eps_LR[a, b] * omega_ab[i, a, b] for a in A for b in B) +
                mdl.sum(eps_RC[b, c] * omega_bc[i, b, c] for b in B for c in C)
            ) + D_DU_inv[i] + D_CU_inv[i] + D_Core_inv[i]
            for i in I
        )
        mdl.minimize(objective)
        print(f" Objective function defined for {num_SFRs} SFRs.")

        # === Save Objective Function to File ===
        objective_path = os.path.join(sfr_output_dir, r"objective_SFR_{num_SFRs}_case_{case_idx+1}.txt")
        
        with open(objective_path, "w", encoding='utf-8') as file:
            file.write(f"Objective Function for {num_SFRs} SFRs - {case['name']}:\n\n")
            file.write(f"Scaling factors: Total={case['total_mult']}, Rho={case['rho_mult']}\n\n")
            
            # Write objective function structure
            file.write("Objective Function: MINIMIZE\n")
            file.write("=" * 50 + "\n\n")
            
            file.write("Mathematical Expression:\n")
            file.write("minimize: Sum(i in I) [theta(i) × (Sum(a in A,b in B) epsilon_LR(a,b) × omega_ab(i,a,b) + Sum(b in B,c in C) epsilon_RC(b,c) × omega_bc(i,b,c)) + D_DU_inv(i) + D_CU_inv(i) + D_Core_inv(i)]\n\n")
            
            file.write("Components:\n")
            file.write("- Transmission Delay: theta(i) × (epsilon_LR + epsilon_RC)\n")
            file.write("- Processing Delays: D_DU_inv(i) + D_CU_inv(i) + D_Core_inv(i)\n\n")
            
            file.write("Parameter Values:\n")
            file.write(f"- Number of SFRs (I): {num_SFRs}\n")
            file.write(f"- Local DCs (A): {len(A)}\n")
            file.write(f"- Regional DCs (B): {len(B)}\n")
            file.write(f"- Core DCs (C): {len(C)}\n\n")
            
            file.write("Transmission Delay Coefficients:\n")
            for a in A:
                for b in B:
                    file.write(f"- epsilon_LR({a},{b}) = {eps_LR[a,b]}\n")
            for b in B:
                for c in C:
                    file.write(f"- epsilon_RC({b},{c}) = {eps_RC[b,c]}\n")
            
            file.write("\nSFR Theta Values (Gbps):\n")
            for i in I:
                file.write(f"- theta({i}) = {theta[i]:.3f}\n")
            
            file.write(f"\nCPLEX Objective Expression:\n")
            file.write(f"{objective}\n")

        print(f" Objective function saved to: {objective_path}")

        print(f"\n=== Step 7: Solve the Model for {num_SFRs} SFRs ===")
        solution = mdl.solve(log_output=True)

        case_result = {
            "case_name": case["name"],
            "total_mult": case["total_mult"],
            "rho_mult": case["rho_mult"],
            "num_sfrs": num_SFRs,
            "feasible": solution is not None,
            "objective_value": solution.objective_value if solution else None
        }

        # === Save Solution and Objective Value to File ===
        solution_path = os.path.join(sfr_output_dir, r"solution_SFR_{num_SFRs}_case_{case_idx+1}.txt")
        
        with open(solution_path, "w", encoding='utf-8') as file:
            file.write(f"Solution for {num_SFRs} SFRs - {case['name']}:\n\n")
            file.write(f"Scaling factors: Total={case['total_mult']}, Rho={case['rho_mult']}\n\n")
            
            if solution:
                file.write("OPTIMAL SOLUTION FOUND\n")
                file.write("=" * 50 + "\n\n")
                file.write(f"Objective Value (Total Delay): {solution.objective_value:.6f} ms\n\n")
                
                # Write detailed solution breakdown
                file.write("Solution Breakdown:\n")
                file.write("-" * 30 + "\n\n")
                
                # SFR assignments
                file.write("SFR Assignments:\n")
                for i in I:
                    a_assigned = [a for a in A if alpha[a, i].solution_value > 0.5]
                    b_assigned = [b for b in B if beta[b, i].solution_value > 0.5]
                    c_assigned = [c for c in C if gamma[c, i].solution_value > 0.5]
                    
                    if a_assigned and b_assigned and c_assigned:
                        file.write(f"SFR {i}: Local DC {a_assigned[0]}, Regional DC {b_assigned[0]}, Core DC {c_assigned[0]}\n")
                
                file.write("\nProcessing Delays (Inverse Values):\n")
                for i in I:
                    file.write(f"SFR {i}: D_DU_inv={D_DU_inv[i].solution_value:.6f}, D_CU_inv={D_CU_inv[i].solution_value:.6f}, D_Core_inv={D_Core_inv[i].solution_value:.6f}\n")
                
                # Detailed breakdown for first SFR
                if len(I) > 0:
                    sfr_id = 0
                    file.write(f"\nDetailed Analysis for SFR {sfr_id}:\n")
                    file.write("-" * 40 + "\n")
                    
                    a_assigned = [a for a in A if alpha[a, sfr_id].solution_value > 0.5][0]
                    b_assigned = [b for b in B if beta[b, sfr_id].solution_value > 0.5][0]
                    c_assigned = [c for c in C if gamma[c, sfr_id].solution_value > 0.5][0]
                    
                    eps_lr = eps_LR[a_assigned, b_assigned]
                    eps_rc = eps_RC[b_assigned, c_assigned]
                    trans_delay = theta[sfr_id] * (eps_lr + eps_rc)
                    
                    du_inv = D_DU_inv[sfr_id].solution_value
                    cu_inv = D_CU_inv[sfr_id].solution_value
                    core_inv = D_Core_inv[sfr_id].solution_value
                    
                    total_delay = trans_delay + du_inv + cu_inv + core_inv
                    
                    file.write(f"Parameters: theta={theta[sfr_id]:.3f} Gbps\n")
                    file.write(f"Assigned DCs: Local={a_assigned}, Regional={b_assigned}, Core={c_assigned}\n")
                    file.write(f"Transmission Delay: {theta[sfr_id]:.3f} × ({eps_lr:.4f} + {eps_rc:.4f}) = {trans_delay:.6f} ms\n")
                    file.write(f"Processing Delays: DU={du_inv:.6f}, CU={cu_inv:.6f}, Core={core_inv:.6f} ms\n")
                    file.write(f"Total Delay: {total_delay:.6f} ms\n")
                    
            else:
                file.write("NO FEASIBLE SOLUTION FOUND\n")
                file.write("=" * 50 + "\n\n")
                file.write("The optimization problem has no feasible solution.\n")
                file.write("This might be due to:\n")
                file.write("- Insufficient resource capacities\n")
                file.write("- Conflicting constraints\n")
                file.write("- Infeasible parameter combinations\n")

        print(f" Solution saved to: {solution_path}")

        if solution:
            print(f"\n ✓ Optimal Solution Found for {num_SFRs} SFRs - {case['name']}!")
            print(f"Total Delay Objective Value: {round(solution.objective_value, 6)}")
            
            # Update objective file with solution value
            with open(objective_path, "a", encoding='utf-8') as file:
                file.write(f"\nSOLUTION RESULT:\n")
                file.write(f"Objective Value: {solution.objective_value:.6f} ms\n")
                file.write(f"Status: OPTIMAL\n")
            
            # Store detailed solution info
            case_result["solution_details"] = {
                "alpha_values": {(a, i): alpha[a, i].solution_value for a in A for i in I},
                "beta_values": {(b, i): beta[b, i].solution_value for b in B for i in I},
                "gamma_values": {(c, i): gamma[c, i].solution_value for c in C for i in I},
                "D_DU_inv": {i: D_DU_inv[i].solution_value for i in I},
                "D_CU_inv": {i: D_CU_inv[i].solution_value for i in I},
                "D_Core_inv": {i: D_Core_inv[i].solution_value for i in I}
            }

            print(f"\n===  Full Breakdown for First SFR (SFR Count: {num_SFRs}) ===")
            if num_SFRs > 0:
                sfr_id = 0  # First SFR

                print(f"\n▶ Breakdown for SFR {sfr_id} (out of {num_SFRs} total SFRs):\n")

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