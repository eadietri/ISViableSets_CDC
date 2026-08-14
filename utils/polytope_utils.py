import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import itertools
import pandas as pd
import os


def hit_and_run_halfspace(A, b, x0, n_samples=1000, burn_in=100):
    """
    Samples uniformly from a polytope defined by Ax <= b.

    Parameters:
    A : (m, d) array of halfspace normals
    b : (m,) array of offsets
    x0 : (d,) starting point (MUST be strictly inside the polytope)
    """
    m, d = A.shape
    samples = np.zeros((n_samples, d))
    current_x = np.array(x0, dtype=float)

    for i in range(n_samples + burn_in):
        # 1. Pick a random direction (Uniform on unit sphere)
        direction = np.random.normal(size=d)
        direction /= np.linalg.norm(direction)

        # 2. Find intersection points with Ax <= b
        # Condition: A(x + lambda*d) <= b  =>  lambda(A*d) <= b - A*x
        denom = A @ direction
        numerator = b - A @ current_x

        # Separate indices where the ray points towards or away from constraints
        pos_idx = denom > 1e-12
        neg_idx = denom < -1e-12

        # 3. Calculate the interval [lambda_min, lambda_max]
        # For denom > 0: lambda <= num/denom
        # For denom < 0: lambda >= num/denom
        upper_bounds = numerator[pos_idx] / denom[pos_idx]
        lower_bounds = numerator[neg_idx] / denom[neg_idx]

        l_max = np.min(upper_bounds) if upper_bounds.size > 0 else np.inf
        l_min = np.max(lower_bounds) if lower_bounds.size > 0 else -np.inf

        # Safety check: if the polytope is bounded, these shouldn't be inf
        if np.isinf(l_max) or np.isinf(l_min):
            raise ValueError("Polytope is unbounded in this direction.")

        # 4. Sample lambda uniformly and update
        l_step = np.random.uniform(l_min, l_max)
        current_x += l_step * direction

        if i >= burn_in:
            samples[i - burn_in] = current_x

    return samples

def Chebyshev_center(A, b):
    m, d = A.shape
    # norms of rows of A
    norms = np.linalg.norm(A, axis=1)
    # Maximize radius r: Ax + r*||a_i|| <= b
    c = np.zeros(d + 1)
    c[-1] = -1  # Maximize r (minimize -r)

    # [A | norms] @ [x | r] <= b
    A_lp = np.hstack([A, norms.reshape(-1, 1)])
    res = linprog(c, A_ub=A_lp, b_ub=b, bounds=(None, None))

    if res.success:
        return res.x[:-1]
    raise ValueError("Could not find an interior point. Is the polytope empty?")

def sample_from_polytope(A, b, n_samples, bounds):
    """
    Only works for 2D
    Rejection sampling inside Ax <= b
    
    bounds: [(h_min, h_max), (v_min, v_max)]
    """
    samples = []
    
    while len(samples) < n_samples:
        # sample in bounding box
        x = np.array([
            np.random.uniform(bounds[0][0], bounds[0][1]),
            np.random.uniform(bounds[1][0], bounds[1][1])
        ])
        
        if np.all(A @ x <= b):
            samples.append(x)
    
    return np.array(samples)


def sample_from_box(bounds, n_samples):
    dim = len(bounds)
    return np.array([
        [np.random.uniform(bounds[i][0], bounds[i][1]) for i in range(dim)]
        for _ in range(n_samples)
    ])

def plot_polytope_2d(A, b, ax=None, xlim=(-10, 10), ylim=(-10, 10),
                     color='red', alpha=0.3, edge_color='navy',
                     label=None, n_grid=500):
    """
    Plot a 2D polytope defined by Ax <= b.
    
    Works by finding vertices via pairwise constraint intersections,
    then computing the convex hull for clean polygon rendering.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # --- Find vertices: intersect all pairs of constraint lines ---
    vertices = []
    n = len(b)
    for i, j in itertools.combinations(range(n), 2):
        A_pair = A[[i, j], :]
        b_pair = b[[i, j]]
        # Skip if rows are (near-)parallel
        if abs(np.linalg.det(A_pair)) < 1e-10:
            continue
        try:
            v = np.linalg.solve(A_pair, b_pair)
        except np.linalg.LinAlgError:
            continue
        # Keep only if it satisfies ALL constraints (with tolerance)
        if np.all(A @ v <= b + 1e-9):
            # And lies within the plot bounds
            if xlim[0] <= v[0] <= xlim[1] and ylim[0] <= v[1] <= ylim[1]:
                vertices.append(v)

    if len(vertices) < 3:
        print("Warning: fewer than 3 vertices found — polytope may be unbounded in plot window.")
        return ax

    vertices = np.array(vertices)

    # --- Convex hull for ordered polygon rendering ---
    hull = ConvexHull(vertices)
    poly_pts = vertices[hull.vertices]

    patch = plt.Polygon(poly_pts, closed=True, 
                        facecolor=color, alpha=alpha,
                        edgecolor=edge_color, linewidth=4,
                        label=label)
    ax.add_patch(patch)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.4)
    if label:
        ax.legend()

    return ax

def get_polytope_vertices(A, b):
    """Exact vertex enumeration via LP — no extra dependencies."""
    n = A.shape[1]
    vertices = []
    
    # Find center via Chebyshev
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    A_norm = A / norms
    b_norm = b / norms.ravel()
    
    c = np.zeros(n + 1); c[-1] = -1.0
    A_lp = np.hstack([A_norm, np.ones((len(b), 1))])
    res = linprog(c, A_ub=A_lp, b_ub=b_norm, bounds=[(None,None)]*n + [(0,None)])
    center = res.x[:n]
    
    # Enumerate vertices by optimizing in many directions
    angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    
    for d in directions:
        res = linprog(-d, A_ub=A, b_ub=b, bounds=[(None,None)]*n)
        if res.status == 0:
            vertices.append(res.x)
    
    vertices = np.array(vertices)
    
    # Remove duplicates
    rounded = np.round(vertices, decimals=6)
    vertices = np.unique(rounded, axis=0)
    
    # Sort by angle around center
    angles_out = np.arctan2(vertices[:,1] - center[1], 
                            vertices[:,0] - center[0])
    vertices = vertices[np.argsort(angles_out)]
    vertices = np.vstack([vertices, vertices[0]])
    
    return vertices

    
def intersect_with_polytope(Agp, bgp, Asafe, bsafe):
    """
    Extracts the GP set estimate and intersects it with a polytope A_clip @ x <= b_clip.
    
    Parameters:
        gp       : fitted GaussianProcessRegressor
        A_clip   : np.ndarray, shape (m2, d) — constraint matrix of clipping polytope
        b_clip   : np.ndarray, shape (m2,)  — constraint vector of clipping polytope
    
    Returns:
        A_int : combined constraint matrix of intersection
        b_int : combined constraint vector
        vol   : volume estimate of intersection (via sampled convex hull)
    """
    def _sample_polytope_interior(A, b, n_samples=2000):
        """
        Sample interior points of polytope {x : A @ x <= b} using hit-and-run MCMC.
        Finds a feasible starting point via LP, then samples from the interior.
        """
        from scipy.optimize import linprog

        d = A.shape[1]

        # Find a feasible interior point using LP with slack variable
        # min -s  s.t.  A @ x + s*1 <= b,  s >= 0
        # Augmented variable z = [x; s]
        c = np.zeros(d + 1); c[-1] = -1.0
        A_aug = np.hstack([A, np.ones((A.shape[0], 1))])
        bounds = [(None, None)] * d + [(0, None)]

        res = linprog(c, A_ub=A_aug, b_ub=b, bounds=bounds, method='highs')
        if res.status != 0 or res.x[-1] <= 1e-8:
            return None  # Polytope is empty or nearly so

        x0 = res.x[:d]

        # Hit-and-run sampling
        samples = []
        x = x0.copy()
        rng = np.random.default_rng(0)

        for _ in range(n_samples + 500):  # 500 burn-in
            direction = rng.standard_normal(d)
            direction /= np.linalg.norm(direction)

            # Compute step size bounds: A(x + t*dir) <= b  =>  t*(A@dir) <= b - A@x
            residuals = b - A @ x        # shape (m,)
            Ad = A @ direction           # shape (m,)

            with np.errstate(divide='ignore'):
                t_max = np.min(np.where(Ad > 1e-12, residuals / Ad,  np.inf))
                t_min = np.max(np.where(Ad < -1e-12, residuals / Ad, -np.inf))

            if t_max <= t_min:
                continue

            t = rng.uniform(t_min, t_max)
            x = x + t * direction
            samples.append(x.copy())

        return np.array(samples[500:]) 
    # Stack constraints — intersection is simply the union of half-space constraints
    A_int = np.vstack([Agp, Asafe])
    b_int = np.concatenate([bgp, bsafe])

    # Estimate volume by finding vertices of the intersection via linear programming
    # Sample points satisfying ALL constraints, then take their convex hull
    points = _sample_polytope_interior(A_int, b_int)

    if points is None or len(points) < 4:
        return A_int, b_int, 0.0

    hull = ConvexHull(points)
    return A_int, b_int, hull.volume

def export_polytope_for_tikz(A, b, file, out_dir="."):
    verts = get_polytope_vertices(A, b)
    pd.DataFrame(verts, columns=['h', 'v']).to_csv(
        os.path.join(out_dir, file), index=False)