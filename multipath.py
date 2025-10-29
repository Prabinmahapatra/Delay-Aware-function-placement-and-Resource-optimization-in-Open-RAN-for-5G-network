# Final DOcplex Multipath Model (Testable with Linearized Delay Approximation)

from docplex.mp.model import Model

# === Define Set Sizes ===
num_SFRs = 4
num_local_DC = 2
num_regional_DC = 2
num_core_DC = 1

# === Sets ===
I = range(num_SFRs)
A = range(num_local_DC)
B = range(num_regional_DC)
C = range(num_core_DC)

# === Parameters ===
theta = {i: 0.3 for i in I} #GBPS  
SL = {a: 2000000 for a in A}
SR = {b: 3000000 for b in B}
SC = {c: 4000000 for c in C}
FL, FR, FC = 1.0, 1.0, 1.0

eps_LR = {(a, b): 0.01 for a in A for b in B}
eps_RC = {(b, c): 0.01 for b in B for c in C}

# === Model ===
mdl = Model("Multipath_ORAN", ignore_names=True)

# === Variables ===
pi_L = mdl.continuous_var_dict(((a, i) for a in A for i in I), lb=0, name="pi_L")
pi_R = mdl.continuous_var_dict(((b, i) for b in B for i in I), lb=0, name="pi_R")
pi_C = mdl.continuous_var_dict(((c, i) for c in C for i in I), lb=0, name="pi_C")
r_LR = mdl.continuous_var_dict(((i, a, b) for i in I for a in A for b in B), lb=0, name="r_LR")
r_RC = mdl.continuous_var_dict(((i, b, c) for i in I for b in B for c in C), lb=0, name="r_RC")

# === Constraints ===
for i in I:
    mdl.add_constraint(mdl.sum(pi_L[a, i] for a in A) == theta[i])
    mdl.add_constraint(mdl.sum(pi_R[b, i] for b in B) == theta[i])
    mdl.add_constraint(mdl.sum(pi_C[c, i] for c in C) == theta[i])
    
    for a in A:
        mdl.add_constraint(mdl.sum(r_LR[i, a, b] for b in B) == pi_L[a, i])
    for b in B:
        mdl.add_constraint(mdl.sum(r_LR[i, a, b] for a in A) == pi_R[b, i])
        mdl.add_constraint(mdl.sum(r_RC[i, b, c] for c in C) == pi_R[b, i])
    for c in C:
        mdl.add_constraint(mdl.sum(r_RC[i, b, c] for b in B) == pi_C[c, i])

# === Objective ===
# Safe linear approximation using inverse fixed delay coefficients (penalize overloads)
eps = 1e-6

processing_delay = mdl.sum(
    pi_L[a, i] * (1.0 / (SL[a] * FL + eps))
    for i in I for a in A
) + mdl.sum(
    pi_R[b, i] * (1.0 / (SR[b] * FR + eps))
    for i in I for b in B
) + mdl.sum(
    pi_C[c, i] * (1.0 / (SC[c] * FC + eps))
    for i in I for c in C
)

transmission_delay = mdl.sum(
    eps_LR[a, b] * r_LR[i, a, b] + eps_RC[b, c] * r_RC[i, b, c]
    for i in I for a in A for b in B for c in C
)

mdl.minimize(transmission_delay + processing_delay)

# === Solve ===
solution = mdl.solve(log_output=True)
if solution:
    print("Minimum Total Delay:", solution.objective_value)
else:
    print("No solution found.")







    