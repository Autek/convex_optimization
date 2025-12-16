# %%%%%%%%%%%%%%%%%%%%%% MGT-418 Convex Optimization %%%%%%%%%%%%%%%%%%%%%%%%

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.io import loadmat

# ------------------- Load data -------------------
mat = loadmat("p2data2.mat")
x = np.asarray(mat['x'], dtype=float)
y = np.asarray(mat['y'], dtype=float).reshape(-1)
m, d = x.shape

# ------------------- Parameters -------------------
rho = 1e-4   # regularization parameter
sigma = 3.0  # bandwidth of Gaussian kernel

# Dual problem with Gaussian kernel
# Solve the dual problem (4) with the Gaussian kernel
# Denote the dual decision variables by lambda
# +-----------------+
# | Your Code Here! |
# +-----------------+

from scipy.spatial.distance import cdist

def gaussian_kernel(X1, X2, sigma):
    """
    Compute Gaussian (RBF) kernel matrix.
    K(x, x') = exp(-||x - x'||^2 / (2 * sigma^2))
    """
    sq_dists = cdist(X1, X2, metric='sqeuclidean')
    return np.exp(-sq_dists / (2 * sigma**2))

# Compute kernel matrix
K = gaussian_kernel(x, x, sigma)

# Construct Q matrix: Q_ij = y_i * y_j * K(x_i, x_j)
Y = np.diag(y)
Q = Y @ K @ Y
Q = (Q + Q.T) / 2  # Enforce symmetry for numerical stability
Q = Q + 1e-10 * np.eye(m)  # Add small regularization for conditioning

# Decision variable: lambda in R^m
lam = cp.Variable(m)

# Dual objective function:
# min: -sum(lambda_i) + (m/2) * sum(lambda_i^2) + (1/(2*rho)) * lambda^T Q lambda
Q_param = cp.psd_wrap(Q)
objective = cp.Minimize(
    -cp.sum(lam) + (m/2) * cp.sum_squares(lam) + (1/(2*rho)) * cp.quad_form(lam, Q_param)
)

# Constraints: sum(lambda_i * y_i) = 0, 0 <= lambda_i <= 1/m
constraints = [
    lam @ y == 0,       # Dual constraint: sum of weighted labels equals zero
    lam >= 0,           # Non-negativity
    lam <= 1/m          # Upper bound from C-SVM formulation
]

# Solve dual problem
prob = cp.Problem(objective, constraints)
prob.solve(solver=cp.CLARABEL, verbose=False)

lambda_opt = lam.value
dual_obj = -prob.value

print(f"Dual objective: {dual_obj:.6f}")
print(f"Support vectors: {np.sum(lambda_opt > 1e-6)}")


# Compute optimal b (denote by b_opt) using the optimal dual solution

# +-----------------+
# | Your Code Here! |
# +-----------------+

# Identify margin support vectors: 0 < lambda_i < 1/m (satisfy complementary slackness)
margin_sv_idx = np.where((lambda_opt > 1e-6) & (lambda_opt < 1/m - 1e-6))[0]

# Fallback: use all support vectors if no margin SVs found
if len(margin_sv_idx) == 0:
    margin_sv_idx = np.where(lambda_opt > 1e-6)[0]

# For this dual formulation with (m/2)||lambda||^2 regularization,
# the KKT conditions show the decision function should be scaled by 1/rho
f_train_no_bias = (1/rho) * (lambda_opt * y) @ K

# For margin SVs: y_j * (f_j - b) = 1
b_values = []
for j in margin_sv_idx:
    f_j = f_train_no_bias[j]
    b_j = y[j] * (m * lambda_opt[j] - 1) + f_j
    b_values.append(b_j)

b_opt = np.mean(b_values)
print(f"Optimal bias: {b_opt:.6f}")

# ------------------- Discretization & labels (100 points per feature) -------------------
# Discretize each feature range to 100 discretization points to get 100^d
# total number of discretization points in the feature space
# Construct a feature matrix (denote by feature) of discretization points
# Specifically, feature will be a matrix in R^((100^d) x d), where each row
# represents a distinct feature vector
# Compute the label of each discrete point by using optimal w and b
# Construct a label vector (denoted by label) containing the respective labels
# Specifically, label will be a vector in R^((100^d) x 1)

# +-----------------+
# | Your Code Here! |
# +-----------------+

# Create discretization grid over feature space
n_grid = 100
grid_axes = []
for j in range(d):
    min_val = x[:, j].min()
    max_val = x[:, j].max()
    margin = 0.1 * (max_val - min_val)
    grid_axes.append(np.linspace(min_val - margin, max_val + margin, n_grid))

# Construct feature matrix: (n_grid^d) x d
grid_mesh = np.meshgrid(*grid_axes)
feature = np.column_stack([grid_mesh[i].ravel() for i in range(d)])

# Compute decision function: f(x) = (1/rho) * sum_i lambda_i * y_i * K(x_i, x) - b
K_test = gaussian_kernel(x, feature, sigma)
label = (1/rho) * (lambda_opt * y) @ K_test - b_opt

# ------------------- Visualization -------------------
# feel free to comment out and construct your own plots.
m_light_red  = label >= 1
m_dark_red   = (label >= 0) & (label < 1)
m_dark_blue  = (label < 0)  & (label > -1)
m_light_blue = label <= -1
plt.figure(figsize=(7, 6))
ax = plt.gca()
ax.set_facecolor("white")  # improve contrast
 
# plot light regions first (more transparent)
plt.scatter(feature[m_light_blue, 0], feature[m_light_blue, 1],
            s=23, c=[[0, 0.3, 1, 0.25]], marker='.', edgecolors='none',
            zorder=1, rasterized=True)
plt.scatter(feature[m_light_red, 0], feature[m_light_red, 1],
            s=23, c=[[1, 0.3, 0, 0.25]], marker='.', edgecolors='none',
            zorder=2, rasterized=True)
 
# plot dark regions on top (less transparent)
plt.scatter(feature[m_dark_blue, 0], feature[m_dark_blue, 1],
            s=23, c=[[0, 0, 1, 0.6]], marker='.', edgecolors='none',
            zorder=3, rasterized=True)
plt.scatter(feature[m_dark_red, 0], feature[m_dark_red, 1],
            s=23, c=[[1, 0, 0, 0.6]], marker='.', edgecolors='none',
            zorder=4, rasterized=True)
 
# training points on top
train_red  = (y >= 1)
train_blue = ~train_red
plt.scatter(x[train_blue, 0], x[train_blue, 1],
            s=35, c=[[0, 0, 1, 1.0]], marker='o', edgecolors='none',
            zorder=5)
plt.scatter(x[train_red, 0], x[train_red, 1],
            s=35, c=[[1, 0, 0, 1.0]], marker='o', edgecolors='none',
            zorder=6)
 
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
