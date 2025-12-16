import matplotlib.pyplot as plt
import numpy as np
import pickle
from sklearn.decomposition import PCA
from scipy.spatial import ConvexHull

with open("q32.pkl", "rb") as f:
    data = pickle.load(f)
    A = data["A"]
    L = data["L"]
    d = data["d"]

S = [Ai @ Ai.T for Ai in A]

# ------------------------------------
# Frank–Wolfe for D-opt
# ------------------------------------
# YOUR CODE HERE
K = A.shape[2]
A_flat = A.transpose(0, 2, 1).reshape(-1, d)

T = 2000
tolerance = 1e-3

pi = np.ones(L) / L

V_t = np.zeros((d, d))
for i in range(L):
    V_t += pi[i] * S[i]

for t in range(1, T + 1):
    try:
        V_inv = np.linalg.inv(V_t)
    except np.linalg.LinAlgError:
        V_inv = np.linalg.inv(V_t + 1e-6 * np.eye(d))
    
    X = A_flat @ V_inv
    diags = np.sum(X * A_flat, axis=1)
    grads = diags.reshape(L, K).sum(axis=1)
    
    i_star = np.argmax(grads)
    gap = grads[i_star] - d
    
    if gap <= tolerance:
        break
    
    gamma = 2.0 / (t + 2.0)
    pi = (1 - gamma) * pi
    pi[i_star] += gamma
    V_t = (1 - gamma) * V_t + gamma * S[i_star]

pi_star = pi  # YOUR CODE HERE

V_star = sum(pi_star[i] * S[i] for i in range(L))
s = np.array([np.trace(S[i] @ np.linalg.inv(V_star)) for i in range(L)])
print(f"support size: {np.sum(pi_star > 1e-4)} / {L}")
k=25

top_k_ids = np.argsort(-s)[:k]


# --- Verify Optimality Condition ---
active_ids = np.where(pi_star > 1e-4)[0]
s_active = s[active_ids]
print(f"Active s_i -> Mean: {np.mean(s_active):.4f}")


list_vec = np.array([np.mean(Ai, axis=1) for Ai in A])

Z = PCA(n_components=2).fit_transform(list_vec)

plt.figure(figsize=(8, 6))

sel_top = np.zeros(L, dtype=bool); sel_top[top_k_ids] = True
sel_other = ~(sel_top)

plt.scatter(Z[sel_other,0], Z[sel_other,1], s=10, alpha=0.1, color='gray', label="Other")
plt.scatter(Z[sel_top,0], Z[sel_top,1], s=40, alpha=0.9, color='green', label=f"Top-{k} (Most Informative)")

# Draw 2D Convex Hulls
for points, color in [(Z[sel_top], 'green')]:
    hull = ConvexHull(points)
    for simplex in hull.simplices:
        plt.plot(points[simplex, 0], points[simplex, 1], color=color, linestyle='--', lw=2)
    plt.fill(points[hull.vertices,0], points[hull.vertices,1], color=color, alpha=0.1)

plt.legend()
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.tight_layout()
plt.savefig("p5q32.png")

plt.show()


