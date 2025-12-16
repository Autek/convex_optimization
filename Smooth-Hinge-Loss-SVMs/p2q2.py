# %%%%%%%%%%%%%%%%%%%%%% MGT-418 Convex Optimization %%%%%%%%%%%%%%%%%%%%%%%%
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.io import loadmat

# ------------------- Load data -------------------
mat = loadmat('p2data1.mat')
# mat = loadmat('p2data2.mat') #uncomment to solve for the second data set

x = np.asarray(mat['x'], dtype=float)
y = np.asarray(mat['y'], dtype=float).reshape(-1)
m, d = x.shape

# ------------------- Parameters -------------------
rho = 1e-4  # regularization parameter

# Solve SVM problem with smooth Hinge loss to compute the SVM coefficients
# w and b (denote them by w and b and describe w as a column vector)
# +-----------------+
# | Your Code Here! |
# +-----------------+

# Define decision variables
w = cp.Variable((d, 1))  # Weight vector (d x 1)
b = cp.Variable()        # Bias term (scalar)
t = cp.Variable(m)       # Auxiliary variables for smooth hinge loss (m,)
s = cp.Variable(m)       # Upper bound variables for epigraph formulation (m,)

# Objective: minimize average smooth hinge loss + L2 regularization
# min (1/m) * sum(s_i) + (rho/2) * ||w||^2
objective = cp.Minimize((1/m) * cp.sum(s) + (rho/2) * cp.sum_squares(w))

# Constraints for smooth hinge loss epigraph formulation
# For each sample i, the smooth hinge loss is encoded via:
#   1. s_i >= (1/2)t_i^2 + 1 - y_i(w^T x_i - b) + t_i  (smooth hinge upper bound)
#   2. s_i >= (1/2)t_i^2  (convex quadratic lower bound)
constraints = []
for i in range(m):
    # Constraint 1: Smooth hinge loss bound
    margin = y[i] * (w.T @ x[i, :].reshape(-1, 1) - b)
    constraints.append(0.5 * t[i]**2 + 1 - margin + t[i] <= s[i])

    # Constraint 2: Quadratic lower bound
    constraints.append(0.5 * t[i]**2 <= s[i])

# Solve the QCQP problem
prob = cp.Problem(objective, constraints)
prob.solve(solver=cp.CLARABEL)

# Extract optimal solution
w_val = w.value.flatten()
b_val = b.value

print(f"Objective*: {prob.value:.6f}  ||w||={np.linalg.norm(w_val):.4f}  b={b_val:.4f}")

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

# Create a 100^d grid of discretization points across the feature space
n_grid = 100

# Generate grid along each feature dimension with margin for better visualization
grid_axes = []
for j in range(d):
    min_val = x[:, j].min()
    max_val = x[:, j].max()
    margin = 0.1 * (max_val - min_val)
    grid_axes.append(np.linspace(min_val - margin, max_val + margin, n_grid))

# Construct feature matrix (100^d x d) of all grid points
if d == 2:
    # Efficient meshgrid for 2D case
    grid_mesh = np.meshgrid(*grid_axes)
    feature = np.column_stack([grid_mesh[i].ravel() for i in range(d)])
else:
    # General case for higher dimensions
    from itertools import product
    feature = np.array(list(product(*grid_axes)))

# Compute decision function values: f(x) = w^T x - b
# Positive values indicate class +1, negative values indicate class -1
label = feature @ w_val - b_val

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
