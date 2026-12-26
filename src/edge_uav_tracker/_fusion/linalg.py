"""Small fixed-dimension matrix algebra helpers in pure Python stdlib (no numpy required)."""

from __future__ import annotations

Matrix = list[list[float]]


def zeros(r: int, c: int) -> Matrix:
    return [[0.0] * c for _ in range(r)]


def eye(n: int) -> Matrix:
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def transpose(a: Matrix) -> Matrix:
    r, c = len(a), len(a[0])
    return [[a[i][j] for i in range(r)] for j in range(c)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    r, k, c = len(a), len(a[0]), len(b[0])
    out = zeros(r, c)
    for i in range(r):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            v = ai[t]
            if v == 0.0:
                continue
            bt = b[t]
            for j in range(c):
                oi[j] += v * bt[j]
    return out


def matadd(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def matsub(a: Matrix, b: Matrix) -> Matrix:
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def symmetrize(a: Matrix) -> Matrix:
    n = len(a)
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def invert_spd(a: Matrix) -> Matrix:
    """Gauss-Jordan inverse with partial pivoting for small (1x1..6x6) innovation matrices."""
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            raise ValueError("Singular matrix in EKF innovation inversion")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = 1.0 / aug[col][col]
        aug[col] = [v * inv_p for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def quad_form(vec: list[float], mat: Matrix) -> float:
    """Compute v^T M v."""
    n = len(vec)
    total = 0.0
    for i in range(n):
        vi = vec[i]
        row = mat[i]
        s = 0.0
        for j in range(n):
            s += row[j] * vec[j]
        total += vi * s
    return total
