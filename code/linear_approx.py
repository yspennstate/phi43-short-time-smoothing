"""Distance between the derivative of the cutoff Phi^4_3 flow and the heat flow.

Spectral Galerkin scheme with the sharp cutoff |k_i| <= n on a dealiased grid,
exponential Euler steps in time, m = 0. Solves the equation for X together with
the linearised equation for J, J(0) = h, and prints the mean of
||J(t) - exp(t(Delta-1)) h|| over independent noises.

    python3 linear_approx.py > linear_approx.csv
"""
import numpy as np

TIMES = [1e-4 * 10 ** (j / 3) for j in range(10)]   # 1e-4 ... 1e-1
CUTOFFS = [4, 8, 16]
SAMPLES = 8


def modes(M):
    f = np.fft.fftfreq(M, 1.0 / M)
    return np.meshgrid(f, f, f, indexing="ij")


def embed(low, n0, M, n):
    """Put the coefficients with |k_i| <= min(n0, n) of `low` on the grid of size M."""
    out = np.zeros((M, M, M), complex)
    a = min(n0, n)
    idx = np.arange(-a, a + 1)
    out[np.ix_(idx % M, idx % M, idx % M)] = low[np.ix_(idx + n0, idx + n0, idx + n0)]
    return out


def reference_data(n0=8, seed=1):
    """Fixed initial value x and two directions h, given by coefficients |k_i| <= n0."""
    rng = np.random.default_rng(seed)
    M = 2 * n0 + 1
    k1, k2, k3 = modes(M)
    r = 1 + 4 * np.pi ** 2 * (k1 ** 2 + k2 ** 2 + k3 ** 2)
    order = np.fft.fftshift
    g = lambda: np.fft.fftn(rng.standard_normal((M, M, M))) / M ** 1.5
    x = order(g() / np.sqrt(2 * r))
    smooth = np.zeros((M, M, M), complex)
    smooth[n0 + 1, n0, n0] = smooth[n0 - 1, n0, n0] = 2 ** -0.5
    k = np.sqrt(k1 ** 2 + k2 ** 2 + k3 ** 2)
    rough = order(g() * np.maximum(k, 1.0) ** -1.6)
    rough /= np.linalg.norm(rough)
    return n0, x, smooth, rough


def constants(n):
    """c = sum of 1/(2 r_k); d = 2 sum C_p C_q / (r_{p+q} + r_p + r_q)."""
    M = 4 * n + 2
    k1, k2, k3 = modes(M)
    r = 1 + 4 * np.pi ** 2 * (k1 ** 2 + k2 ** 2 + k3 ** 2)
    keep = (np.abs(k1) <= n) & (np.abs(k2) <= n) & (np.abs(k3) <= n)
    C = np.where(keep, 1 / (2 * r), 0.0)
    c = C.sum()
    # 1/a = integral of exp(-a s) ds, evaluated on a logarithmic grid in s
    s = np.concatenate([[0.0], np.logspace(-8, 0.7, 120)])
    vals = []
    for u in s:
        a = np.fft.ifftn(C * np.exp(-r * u)).real * M ** 3      # sum C_p e^{-r_p u} e_p
        pair = np.fft.fftn(a * a).real / M ** 3                 # sum over p+q=k
        vals.append(2 * np.sum(np.where(keep, pair * np.exp(-r * u), 0.0)))
    d = np.trapezoid(vals, s) if hasattr(np, "trapezoid") else np.trapz(vals, s)
    return c, d


def run(n, direction, seed, data):
    n0, x0, smooth, rough = data
    M = 4 * n + 2
    k1, k2, k3 = modes(M)
    r = 1 + 4 * np.pi ** 2 * (k1 ** 2 + k2 ** 2 + k3 ** 2)
    keep = (np.abs(k1) <= n) & (np.abs(k2) <= n) & (np.abs(k3) <= n)
    c, d = CONST[n]
    lin = 3 * c - 9 * d
    X = embed(x0, n0, M, n)
    h = embed(smooth if direction == "smooth" else rough, n0, M, n)
    J = h.copy()
    rng = np.random.default_rng(1000 + seed)
    phys = lambda a: np.fft.ifftn(a).real * M ** 3
    spec = lambda a: np.where(keep, np.fft.fftn(a) / M ** 3, 0.0)
    t, out = 0.0, []
    for target in TIMES:
        while t < target * (1 - 1e-12):
            dt = min(max(4e-6, t / 40), target - t, 5e-4)
            x, j = phys(X), phys(J)
            e = np.exp(-r * dt)
            xi = np.fft.fftn(rng.standard_normal((M, M, M))) / M ** 1.5
            noise = np.where(keep, np.sqrt(-np.expm1(-2 * r * dt) / (2 * r)) * xi, 0.0)
            X, J = (e * (X + dt * (lin * X - spec(x ** 3))) + noise,
                    e * (J + dt * (lin * J - spec(3 * x ** 2 * j))))
            t += dt
        out.append(np.linalg.norm(J - np.exp(-r * t) * h))
    return out


if __name__ == "__main__":
    data = reference_data()
    CONST = {n: constants(n) for n in CUTOFFS}
    print("# " + " ".join("n=%d:c=%.4f,d=%.5f" % ((n,) + CONST[n]) for n in CUTOFFS), flush=True)
    print("direction,n,t,mean,stderr", flush=True)
    for n in CUTOFFS:
        count = SAMPLES if n < 16 else 4
        for direction in ("smooth", "rough"):
            res = np.array([run(n, direction, s, data) for s in range(count)])
            for t, m, s in zip(TIMES, res.mean(0), res.std(0, ddof=1) / count ** 0.5):
                print("%s,%d,%.6g,%.6g,%.3g" % (direction, n, t, m, s), flush=True)
