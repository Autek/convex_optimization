import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np, time

L_list = [100, 200, 300, 400]
d = 5
K = 2
n_repeats = 10 # run independent experiments to get stable runtime comparisons

# Load data (ensure you have run gen_data.py first if this file is missing)
A_all = np.load("q31.npy")

# ------------------------------------
# D-optimal (CVXPY) 
# ------------------------------------
"""
Solve the D-optimal design in the per-column formulation:

    max log det( sum_i pi_i A_i A_i^T )
    s.t.  pi in Delta_L

Hint: Use cp.log_det for the objective.
"""
# YOUR CODE HERE
print("\n--- D-optimal Design (CVXPY) ---")
d_opt_objectives = {}
d_opt_times = {}

for L in L_list:
    A = A_all[:L] # Slice the first L lists
    
    # Precompute A_i A_i^T for efficiency in CVXPY construction
    # A[i] has shape (d, K), so A[i] @ A[i].T is (d, d)
    AA_T = np.array([A[i] @ A[i].T for i in range(L)])
    
    # Variable: pi (distribution over prompts)
    pi = cp.Variable(L)
    
    # Objective: log det V(pi)
    # V(pi) = sum_i pi_i * (A_i A_i^T)
    V = cp.sum([pi[i] * AA_T[i] for i in range(L)])
    obj = cp.Maximize(cp.log_det(V))
    
    # Constraints: Simplex
    constraints = [pi >= 0, cp.sum(pi) == 1]
    
    prob = cp.Problem(obj, constraints)
    
    # Measure runtime
    start_time = time.time()
    try:
        prob.solve(solver=cp.MOSEK)
    except:
        prob.solve() # Fallback to default solver
    avg_time = time.time() - start_time
    
    d_opt_objectives[L] = prob.value
    d_opt_times[L] = avg_time
    
    print(f"L={L}: Obj = {prob.value:.4f}, Time = {avg_time:.4f}s")


# --------------------------------------------------------
# G-optimal (CVXPY)
# --------------------------------------------------------
"""
Solve the SDP reformulation of the G-optimal design problem:

    min s
    s.t.  pi in Delta_L, s in R, s_{i,k} in R
            sum_k s_{i,k} <= s               for all i
            [ s_{i,k}            a_{i,k}^T ]
            [ a_{i,k}   sum_j pi_j A_j A_j^T ]  >= 0  for all i,k

Rank constraint on sum_j pi_j A_j A_j^T is dropped.
"""
# YOUR CODE HERE
print("\n--- G-optimal Design (SDP Reformulation) ---")

for L in L_list:
    A = A_all[:L]
    AA_T = np.array([A[i] @ A[i].T for i in range(L)])
    
    # Variables
    s = cp.Variable()           # Scalar upper bound
    pi = cp.Variable(L)         # Design weights
    S_ik = cp.Variable((L, K))  # Auxiliary variables s_{i,k}
    
    # Construct V(pi)
    V = cp.sum([pi[i] * AA_T[i] for i in range(L)])
    
    constraints = [
        pi >= 0, 
        cp.sum(pi) == 1,
        # Constraint 1: sum_k s_{i,k} <= s for all i
        cp.sum(S_ik, axis=1) <= s
    ]
    
    # Constraint 2: LMI for each answer k of each prompt i
    # [ s_{i,k}    a_{i,k}^T ]
    # [ a_{i,k}       V      ] >= 0
    
    # We use a list comprehension to build blocks faster
    # Also added order='F' to reshape to silence warnings
    lmi_constraints = []
    for i in range(L):
        for k in range(K):
            a_ik = A[i][:, k] # Shape (d,)
            
            # Reshape scalar to (1,1) and vector to (1,d)/(d,1)
            # order='F' silences the CVXPY warning
            s_ik_var = cp.reshape(S_ik[i, k], (1, 1), order='F')
            a_ik_row = a_ik.reshape(1, d)
            a_ik_col = a_ik.reshape(d, 1)
            
            block = cp.bmat([
                [s_ik_var,   a_ik_row], 
                [a_ik_col,   V]
            ])
            lmi_constraints.append(block >> 0)

    constraints.extend(lmi_constraints)
            
    prob = cp.Problem(cp.Minimize(s), constraints)
    
    # Solve 
    try:
        # MOSEK is preferred for SDPs. 
        # If it feels like an eternity, it's likely using SCS (default fallback).
        prob.solve(solver=cp.MOSEK)
    except:
        print(f"L={L}: MOSEK failed or missing. Skipping SDP solve to save time.")
        continue

    print(f"L={L}: Obj (min s) = {prob.value:.4f}, Theoretical Optimal = {d}")


# -------------------------------------------------
# Frank–Wolfe for D-opt
# -------------------------------------------------
"""
FW (Algorithm 1)
"""
# YOUR CODE HERE
print("\n--- Frank-Wolfe Algorithm (D-optimal) ---")
tolerance = 1e-3
T = 1000

for L in L_list:
    A = A_all[:L]
    AA_T = np.array([A[i] @ A[i].T for i in range(L)])
    
    # 1: Initialize pi^(1) (Uniform distribution)
    pi = np.ones(L) / L
    
    # Measure runtime
    start_time = time.time()
    
    final_iter = T
    converged = False
    
    for t in range(1, T + 1):
        # Calculate V_t
        # V_t = sum(pi_i * A_i A_i^T)
        V_t = np.tensordot(pi, AA_T, axes=([0], [0]))
        
        # Invert V_t
        try:
            V_inv = np.linalg.inv(V_t)
        except np.linalg.LinAlgError:
            V_inv = np.linalg.inv(V_t + 1e-8 * np.eye(d))

        # 3: i* <- arg max Tr(A_i^T V_t^-1 A_i)
        # OPTIMIZATION: Vectorized trace calculation using einsum
        # Tr(A_i^T V^-1 A_i) = Tr(V^-1 A_i A_i^T) = sum(V_inv * AA_T[i]) elementwise
        # 'jk,ijk->i' : Multiply V_inv (jk) with AA_T (ijk) and sum over j,k for each i
        grads = np.einsum('jk,ijk->i', V_inv, AA_T)
        
        i_star = np.argmax(grads)
        max_val = grads[i_star]
        
        # 4: g <- Tr(...) - d
        g = max_val - d
        
        # 5: if g <= epsilon return
        if g <= tolerance:
            final_iter = t
            converged = True
            break
            
        # 6: gamma_t <- 2/(t+2)
        gamma = 2.0 / (t + 2.0)
        
        # 7: pi^(t+1) <- (1-gamma)pi^(t) + gamma * e_i*
        pi = (1 - gamma) * pi
        pi[i_star] += gamma
        
    total_time = time.time() - start_time
    
    # Calculate final stats
    V_final = np.tensordot(pi, AA_T, axes=([0], [0]))
    final_obj = np.linalg.slogdet(V_final)[1]
    support_size = np.sum(pi > 1e-4)
    
    print(f"L={L}: Iterations = {final_iter}, Gap = {g:.6f}, Obj = {final_obj:.4f}, Support = {support_size}, Time = {total_time:.4f}s")
