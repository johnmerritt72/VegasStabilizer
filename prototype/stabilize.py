"""Prototype 8mm film-scan stabilizer.

Pipeline (mirrors what the Vegas OFX plugin will do):
  1. Detect the film aperture (the picture area inside the overscan / black bars).
  2. Track features frame-to-frame inside an inset of the aperture only, so the
     static gate edges and the bright frame-line don't bias the estimate.
  3. Robustly fit a similarity transform (shift, rotation, scale) per frame pair.
  4. Detect splices / scene cuts and restart the camera path at each one.
  5. Smooth the camera path per segment and warp each frame onto it,
     leaving borders visible (no zoom) by default.

Usage:
  python stabilize.py input.mp4 --out out.mp4 [--smooth 0.5] [--compare]
"""
import argparse
import json
import subprocess
import sys

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Video I/O
# ----------------------------------------------------------------------------

def read_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 18.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f, fps
    cap.release()


class Writer:
    def __init__(self, path, w, h, fps):
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-crf", "16", "-preset", "medium",
             "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------

def detect_aperture(gray_max, thresh=40):
    """Bounding box of the area that is ever bright (the projected picture)."""
    cols = np.where(np.percentile(gray_max, 90, axis=0) > thresh)[0]
    rows = np.where(np.percentile(gray_max, 90, axis=1) > thresh)[0]
    return int(cols[0]), int(rows[0]), int(cols[-1] + 1), int(rows[-1] + 1)


def hist_sig(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


GRID = (8, 6)  # feature buckets across the picture


def grid_features(img, rect, per_cell=12):
    """Corners spread evenly over the picture, so one detailed subject (a face)
    can't supply most of the points."""
    x0, y0, x1, y1 = rect
    gx, gy = GRID
    out = []
    for j in range(gy):
        for i in range(gx):
            cx0 = x0 + (x1 - x0) * i // gx
            cx1 = x0 + (x1 - x0) * (i + 1) // gx
            cy0 = y0 + (y1 - y0) * j // gy
            cy1 = y0 + (y1 - y0) * (j + 1) // gy
            p = cv2.goodFeaturesToTrack(img[cy0:cy1, cx0:cx1], maxCorners=per_cell,
                                        qualityLevel=0.02, minDistance=8, blockSize=7)
            if p is not None:
                out.append(p + np.array([cx0, cy0], np.float32))
    return np.concatenate(out) if out else None


def cells_of(p, rect):
    x0, y0, x1, y1 = rect
    gx, gy = GRID
    i = np.clip(((p[:, 0] - x0) * gx / (x1 - x0)).astype(int), 0, gx - 1)
    j = np.clip(((p[:, 1] - y0) * gy / (y1 - y0)).astype(int), 0, gy - 1)
    return j * gx + i


def estimate_bg(prev_g, cur_g, rect, center, prior=None, max_models=3):
    """Background-seeking estimate: find up to max_models motions (sequential
    RANSAC), and keep the one whose inliers cover the most grid cells, i.e.
    the motion of the widest area (the scene) rather than the most points
    (often a person close to the lens). prior (last step) breaks near-ties.
    Returns (3x3 matrix or None, inlier count, cells covered)."""
    pts = grid_features(prev_g, rect)
    if pts is None or len(pts) < 12:
        return None, 0, 0
    lk = dict(winSize=(25, 25), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_g, prev_g, nxt, None, **lk)
    fb = np.linalg.norm(pts - back, axis=2).ravel()
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
    a_all = pts[good].reshape(-1, 2)
    b_all = nxt[good].reshape(-1, 2)
    cells_all = cells_of(a_all, rect)
    a_c, b_c = a_all - center, b_all - center
    remaining = np.ones(len(a_all), bool)
    best = None
    for _ in range(max_models):
        if remaining.sum() < 12:
            break
        idx = np.where(remaining)[0]
        m, inl = cv2.estimateAffinePartial2D(a_c[idx], b_c[idx], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5,
                                             maxIters=3000, confidence=0.999)
        if m is None:
            break
        inl = idx[inl.ravel() == 1]
        if len(inl) < 10:
            break
        remaining[inl] = False
        cover = len(np.unique(cells_all[inl]))
        score = cover
        if prior is not None:
            # mild preference for continuity with the previous camera motion
            d = np.hypot(m[0, 2] - prior[0, 2], m[1, 2] - prior[1, 2])
            score -= min(d / 20.0, 2.0)
        if best is None or score > best[0]:
            best = (score, m, len(inl), cover)
    if best is None:
        return None, int(good.sum()), 0
    return np.vstack([best[1], [0, 0, 1]]), best[2], best[3]


def estimate(prev_g, cur_g, mask, center):
    """Similarity transform mapping prev -> cur, in center-relative coords.
    Returns (3x3 matrix or None, inlier count)."""
    pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=500, qualityLevel=0.005,
                                  minDistance=12, mask=mask, blockSize=7)
    if pts is None or len(pts) < 12:
        return None, 0
    lk = dict(winSize=(25, 25), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_g, prev_g, nxt, None, **lk)
    fb = np.linalg.norm(pts - back, axis=2).ravel()
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
    if good.sum() < 12:
        return None, int(good.sum())
    a = pts[good].reshape(-1, 2) - center
    b = nxt[good].reshape(-1, 2) - center
    m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                         ransacReprojThreshold=1.5,
                                         maxIters=4000, confidence=0.999)
    if m is None:
        return None, 0
    return np.vstack([m, [0, 0, 1]]), int(inl.sum())


def phase_shift(prev_g, cur_g, rect, scale=0.5):
    """Global translation via phase correlation on the inset aperture.
    Copes with blur and few corners; returns ((dx, dy), response)."""
    x0, y0, x1, y1 = rect
    a = cv2.resize(prev_g[y0:y1, x0:x1], None, fx=scale, fy=scale).astype(np.float32)
    b = cv2.resize(cur_g[y0:y1, x0:x1], None, fx=scale, fy=scale).astype(np.float32)
    # correlate gradients rather than raw brightness (robust to flicker)
    a = cv2.Laplacian(cv2.GaussianBlur(a, (5, 5), 0), cv2.CV_32F)
    b = cv2.Laplacian(cv2.GaussianBlur(b, (5, 5), 0), cv2.CV_32F)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return (dx / scale, dy / scale), resp


def analyze(path, inset=0.06, min_inliers=15, cut_mad=3.0, background_first=True,
            track_scale=0.5):
    """track_scale: resolution used for motion tracking. Half resolution
    tracks the large shapes of the scene (shadow edges, furniture), which
    survive motion blur and film grain far better than fine detail does."""
    frames_g, thumbs, gmax = [], [], None
    fps = 18.0
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    for f, fps in read_frames(path):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        gmax = g.copy() if gmax is None else np.maximum(gmax, g)
        # local contrast boost finds detail in shadows; downscaling (area
        # averaging) suppresses grain/dust so the tracker locks onto real detail
        frames_g.append(cv2.resize(clahe.apply(g), None, fx=track_scale, fy=track_scale,
                                   interpolation=cv2.INTER_AREA))
        thumbs.append(g)
    n = len(frames_g)
    h, w = thumbs[0].shape

    x0, y0, x1, y1 = detect_aperture(gmax)
    aw, ah = x1 - x0, y1 - y0
    mx, my = int(aw * inset), int(ah * inset)
    inner = (x0 + mx, y0 + my, x1 - mx, y1 - my)
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    # the same geometry at tracking resolution
    inner_t = tuple(int(v * track_scale) for v in inner)
    center_t = center * track_scale
    mask = np.zeros(frames_g[0].shape, np.uint8)
    mask[inner_t[1]:inner_t[3], inner_t[0]:inner_t[2]] = 255

    def full_res(m):
        m = m.copy()
        m[:2, 2] /= track_scale
        return m

    # mean abs difference of small thumbnails: spikes at splices
    small = [cv2.resize(t[inner[1]:inner[3], inner[0]:inner[2]], (96, 72)).astype(np.float32)
             for t in thumbs]
    mad = np.array([0.0] + [np.mean(np.abs(small[i] - small[i - 1])) for i in range(1, n)])

    steps, cuts, inliers, source = [np.eye(3)], [0], [0], ["start"]
    prior = None
    for i in range(1, n):
        prior_t = None
        if prior is not None:
            prior_t = prior.copy()
            prior_t[:2, 2] *= track_scale
        if background_first:
            m, ninl, cover = estimate_bg(frames_g[i - 1], frames_g[i], inner_t, center_t, prior_t)
            ok = m is not None and ninl >= min_inliers and cover >= 5
            ninl = ninl if m is not None else 0
        else:
            m, ninl = estimate(frames_g[i - 1], frames_g[i], mask, center_t)
            ok = m is not None and ninl >= min_inliers
        if m is not None:
            m = full_res(m)
        inliers.append(ninl)
        local = np.median(mad[max(1, i - 9):i + 10])
        if mad[i] > max(40.0, cut_mad * local) and ninl < 8:
            cuts.append(i)
            steps.append(np.eye(3))
            source.append("cut")
            prior = None
            continue
        if ok:
            steps.append(m)
            source.append("track")
            prior = m
        else:
            (dx, dy), resp = phase_shift(frames_g[i - 1], frames_g[i], inner_t, scale=1.0)
            if resp > 0.08:
                steps.append(np.array([[1, 0, dx / track_scale], [0, 1, dy / track_scale],
                                       [0, 0, 1.0]]))
                source.append("phase")
            else:
                steps.append(None)
                source.append("interp")
    fill_gaps(steps, cuts)
    return dict(fps=fps, n=n, size=(w, h), aperture=(x0, y0, x1, y1),
                center=center.tolist(), steps=[s.tolist() for s in steps],
                cuts=cuts, inliers=inliers, source=source)


def fill_gaps(steps, cuts):
    """Replace unknown steps with a blend of the nearest known steps in the
    same segment (constant-velocity guess beats 'no motion')."""
    n = len(steps)
    seg = np.searchsorted(cuts, np.arange(n), side="right")
    for i in range(n):
        if steps[i] is not None:
            continue
        cands = []
        for j in list(range(i - 1, -1, -1)) + list(range(i + 1, n)):
            if seg[j] == seg[i] and steps[j] is not None and j not in cuts:
                cands.append((abs(j - i), j))
        cands.sort()
        known = [to_params(steps[j]) for _, j in cands[:2]]
        steps[i] = from_params(np.mean(known, 0)) if known else np.eye(3)


# ----------------------------------------------------------------------------
# Path smoothing
# ----------------------------------------------------------------------------

def to_params(m):
    s = np.hypot(m[0, 0], m[1, 0])
    return np.array([m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0]), np.log(s)])


def from_params(p):
    s, a = np.exp(p[3]), p[2]
    c, sn = s * np.cos(a), s * np.sin(a)
    return np.array([[c, -sn, p[0]], [sn, c, p[1]], [0, 0, 1]])


def gaussian_smooth(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="reflect" if len(x) > r else "edge")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def corridor_smooth(P, radius, tau, iters=6000):
    """Smoothest path S staying within +-radius of the real path P.

    Minimises   sum |S''|^2  +  tau^-4 * sum |S - P|^2
    subject to  |S - P| <= radius   (per parameter, per frame)

    The acceleration term gives slow, eased pans instead of sudden ones; the
    weak pull towards P (time constant tau frames) keeps the path from
    drifting; the corridor caps how far any frame is moved, i.e. the border.
    Solved per column with accelerated projected gradient (FISTA)."""
    n = len(P)
    if n < 4:
        return P.copy()
    w0 = float(tau) ** -4
    L = 2 * (16 + w0)
    S = np.clip(gaussian_smooth(P, tau / 2), P - radius, P + radius)
    Y, t = S.copy(), 1.0
    for _ in range(iters):
        d2 = Y[:-2] - 2 * Y[1:-1] + Y[2:]
        g = np.zeros_like(Y)
        g[:-2] += d2
        g[1:-1] -= 2 * d2
        g[2:] += d2
        g = 2 * g + 2 * w0 * (Y - P)
        S_new = np.clip(Y - g / L, P - radius, P + radius)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Y = S_new + ((t - 1) / t_new) * (S_new - S)
        S, t = S_new, t_new
    return S


def corridor_smooth_admm(P, radius, tau, rho=None, iters=300):
    """Same problem as corridor_smooth, solved by ADMM with a banded direct
    solve, so convergence doesn't slow down for long smoothing times:
        min |D2 S|^2 + w0 |S - P|^2   s.t.  |S - P| <= radius
    split S = Z (Z carries the box constraint)."""
    import scipy.linalg as sla
    n = len(P)
    if n < 4:
        return P.copy()
    w0 = float(tau) ** -4
    if rho is None:
        rho = 4.0 / tau ** 2          # balances the curvature and constraint terms
    # A = 2 D2^T D2 + (2 w0 + rho) I, pentadiagonal; store upper banded form
    d0 = np.full(n, 6.0); d0[[0, -1]] = 1; d0[[1, -2]] = 5
    if n == 4: d0[:] = [1, 5, 5, 1]
    d1 = np.full(n - 1, -4.0); d1[[0, -1]] = -2
    d2 = np.ones(n - 2)
    ab = np.zeros((3, n))
    ab[0, 2:] = 2 * d2
    ab[1, 1:] = 2 * d1
    ab[2, :] = 2 * d0 + 2 * w0 + rho
    cho = sla.cholesky_banded(ab)
    Z = np.clip(gaussian_smooth(P, tau / 2), P - radius, P + radius)
    U = np.zeros_like(P)
    for _ in range(iters):
        S = sla.cho_solve_banded((cho, False), 2 * w0 * P + rho * (Z - U))
        Z = np.clip(S + U, P - radius, P + radius)
        U += S - Z
    return Z


def _penta(n, w0):
    """H = 2 (D2^T D2 + w0 I) as (diag, off1, off2) arrays."""
    d0 = np.full(n, 6.0); d0[[0, -1]] = 1; d0[[1, -2]] = 5
    d1 = np.full(n - 1, -4.0); d1[[0, -1]] = -2
    d2 = np.ones(n - 2)
    return 2 * d0 + 2 * w0, 2 * d1, 2 * d2


def corridor_smooth_pdas(P, radius, tau, max_iter=60):
    """Exact solution of the corridor problem by a primal-dual active-set
    method (Hintermueller et al.), per column:
        min 1/2 S'HS - b'S   s.t.  l <= S <= u,   H = 2(D2'D2 + w0 I), b = 2 w0 P
    Each round fixes the frames believed to touch the corridor and solves the
    rest exactly with a banded Cholesky; usually done in < 15 rounds."""
    import scipy.linalg as sla
    n = len(P)
    if n < 4:
        return P.copy(), 0
    w0 = float(tau) ** -4
    d0, d1, d2 = _penta(n, w0)

    def Hmul(x):
        y = d0 * x
        y[:-1] += d1 * x[1:]; y[1:] += d1 * x[:-1]
        y[:-2] += d2 * x[2:]; y[2:] += d2 * x[:-2]
        return y

    out = np.empty_like(P)
    rounds = 0
    c = 1.0
    for j in range(P.shape[1]):
        p, r = P[:, j], radius[j]
        lo, hi = p - r, p + r
        b = 2 * w0 * p
        S = np.clip(gaussian_smooth(P[:, j:j + 1], tau / 2)[:, 0], lo, hi)
        mu = np.zeros(n)
        prev = None
        for it in range(max_iter):
            up = mu + c * (S - hi) > 0
            dn = mu + c * (S - lo) < 0
            key = (up.tobytes(), dn.tobytes())
            if key == prev:
                break
            prev = key
            act = up | dn
            free = ~act
            S = np.where(up, hi, np.where(dn, lo, S))
            fi = np.where(free)[0]
            if len(fi):
                # banded system on the free frames; neighbours within 2 stay within 2
                Sa = np.where(act, S, 0.0)
                rhs = (b - Hmul(Sa))[fi]
                m = len(fi)
                ab = np.zeros((3, m))
                ab[2] = d0[fi]
                g1 = fi[1:] - fi[:-1]
                ab[1, 1:] = np.where(g1 == 1, d1[np.minimum(fi[:-1], n - 2)],
                                     np.where(g1 == 2, d2[np.minimum(fi[:-1], n - 3)], 0))
                if m > 2:
                    g2 = fi[2:] - fi[:-2]
                    ab[0, 2:] = np.where(g2 == 2, d2[np.minimum(fi[:-2], n - 3)], 0)
                S[fi] = sla.solveh_banded(ab, rhs)
            mu = np.where(act, b - Hmul(S), 0.0)
            rounds = max(rounds, it + 1)
        out[:, j] = np.clip(S, lo, hi)
    return out, rounds


def corridor_smooth_pn(P, radius, tau, max_iter=100, tol=1e-7):
    """Exact corridor smoothing by projected Newton (Bertsekas 1982) with an
    Armijo line search along the projection arc. Per column:
        min f(S) = 1/2 S'HS - b'S   s.t.  lo <= S <= hi
    Newton steps use a banded Cholesky on the free frames, so each iteration
    is O(n); the line search guarantees descent (no cycling)."""
    import scipy.linalg as sla
    n = len(P)
    if n < 4:
        return P.copy(), 0
    w0 = float(tau) ** -4
    d0, d1, d2 = _penta(n, w0)

    def Hmul(x):
        y = d0 * x
        y[:-1] += d1 * x[1:]; y[1:] += d1 * x[:-1]
        y[:-2] += d2 * x[2:]; y[2:] += d2 * x[:-2]
        return y

    def banded_free(fi):
        m = len(fi)
        ab = np.zeros((3, m))
        ab[2] = d0[fi]
        if m > 1:
            g1 = fi[1:] - fi[:-1]
            ab[1, 1:] = np.where(g1 == 1, d1[np.minimum(fi[:-1], n - 2)],
                                 np.where(g1 == 2, d2[np.minimum(fi[:-1], n - 3)], 0))
        if m > 2:
            g2 = fi[2:] - fi[:-2]
            ab[0, 2:] = np.where(g2 == 2, d2[np.minimum(fi[:-2], n - 3)], 0)
        return ab

    out = np.empty_like(P)
    iters_used = 0
    for j in range(P.shape[1]):
        p, r = P[:, j], radius[j]
        lo, hi = p - r, p + r
        b = 2 * w0 * p
        f = lambda x: 0.5 * x @ Hmul(x) - b @ x
        x = np.clip(gaussian_smooth(P[:, j:j + 1], tau / 2)[:, 0], lo, hi)
        scale = max(1.0, np.abs(b).max())
        for it in range(max_iter):
            g = Hmul(x) - b
            pg = x - np.clip(x - g, lo, hi)          # projected gradient
            if np.abs(pg).max() < tol * scale:
                break
            eps = min(1e-3 * r, np.abs(pg).max())
            bind = ((x <= lo + eps) & (g > 0)) | ((x >= hi - eps) & (g < 0))
            fi = np.where(~bind)[0]
            d = np.zeros(n)
            if len(fi):
                d[fi] = -sla.solveh_banded(banded_free(fi), g[fi])
            d[bind] = -g[bind] / d0[bind]
            fx, a = f(x), 1.0
            while True:
                xn = np.clip(x + a * d, lo, hi)
                if f(xn) <= fx + 1e-4 * (g @ (xn - x)) or a < 1e-10:
                    break
                a *= 0.5
            x = xn
            iters_used = max(iters_used, it + 1)
        out[:, j] = x
    return out, iters_used


def corrections(an, smooth_sec=1.1, rot=True, zoom=True, method="gauss",
                max_shift=0.08, max_rot_deg=1.5, max_zoom=0.03):
    """Per-frame warp (3x3, center-relative) that moves each frame onto the
    smoothed camera path. Each segment between cuts is handled independently.

    method="gauss":    plain Gaussian smoothing, window smooth_sec.
    method="corridor": smoothest path within a border limit; max_shift is a
                       fraction of the picture size, max_rot_deg in degrees."""
    n, fps = an["n"], an["fps"]
    x0, y0, x1, y1 = an["aperture"]
    radius = np.array([max_shift * (x1 - x0), max_shift * (y1 - y0),
                       np.radians(max_rot_deg), np.log1p(max_zoom)])
    steps = [np.array(s) for s in an["steps"]]
    bounds = an["cuts"] + [n]
    out = [None] * n
    for a, b in zip(bounds[:-1], bounds[1:]):
        cum = [np.eye(3)]
        for i in range(a + 1, b):
            cum.append(steps[i] @ cum[-1])     # frame a coords -> frame i coords
        P = np.array([to_params(c) for c in cum])
        P[:, 2] = np.unwrap(P[:, 2])
        if method == "corridor":
            S = corridor_smooth(P, radius, smooth_sec * fps)
        else:
            S = gaussian_smooth(P, smooth_sec * fps)
        if not rot:
            S[:, 2] = P[:, 2]
        if not zoom:
            S[:, 3] = P[:, 3]
        for k, i in enumerate(range(a, b)):
            out[i] = from_params(S[k]) @ np.linalg.inv(cum[k])
    return out


# ----------------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------------

def render(path, an, warps, out_path, compare=False, mask_overscan=True):
    w, h = an["size"]
    cx, cy = an["center"]
    x0, y0, x1, y1 = an["aperture"]
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    Ti = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    ow = w * 2 if compare else w
    wr = Writer(out_path, ow, h, an["fps"])
    for i, (f, _) in enumerate(read_frames(path)):
        src = f
        if mask_overscan:
            # keep only the picture: the gate edge / neighbouring-frame strip
            # would otherwise swim around inside the visible border
            src = np.zeros_like(f)
            src[y0:y1, x0:x1] = f[y0:y1, x0:x1]
        M = (T @ warps[i] @ Ti)[:2]
        st = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if compare:
            st = np.hstack([f, st])
            cv2.putText(st, "original", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(st, "stabilized", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        wr.write(st)
    wr.close()


# ----------------------------------------------------------------------------

def jitter_score(an):
    """Mean frame-to-frame motion magnitude (px) excluding cuts."""
    v = [np.hypot(*np.array(s)[:2, 2]) for i, s in enumerate(an["steps"])
         if i not in an["cuts"]]
    return float(np.mean(v)), float(np.percentile(v, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smooth", type=float, default=0.5, help="smoothing window, seconds")
    ap.add_argument("--method", choices=("gauss", "corridor"), default="gauss")
    ap.add_argument("--max-shift", type=float, default=0.08,
                    help="corridor: max frame shift, fraction of picture size")
    ap.add_argument("--max-rot", type=float, default=1.5, help="corridor: max rotation, degrees")
    ap.add_argument("--no-rot", action="store_true")
    ap.add_argument("--no-zoom", action="store_true")
    ap.add_argument("--compare", action="store_true", help="side-by-side output")
    ap.add_argument("--keep-overscan", action="store_true")
    ap.add_argument("--dump", help="write analysis JSON here")
    a = ap.parse_args()

    an = analyze(a.input)
    print(f"frames={an['n']} fps={an['fps']} aperture={an['aperture']} cuts={an['cuts']}")
    inl = np.array(an["inliers"][1:])
    print(f"inliers: median={np.median(inl):.0f} min={inl.min()} "
          f"weak(<25)={int((inl < 25).sum())}")
    src = an["source"]
    print("motion source: " + ", ".join(f"{k}={src.count(k)}" for k in
                                         ("track", "phase", "interp", "cut")))
    print("non-tracked frames:", [(i, s) for i, s in enumerate(src) if s in ("phase", "interp")])
    print("raw jitter  mean/95%% px: %.2f / %.2f" % jitter_score(an))
    if a.dump:
        with open(a.dump, "w") as fh:
            json.dump(an, fh)
    warps = corrections(an, a.smooth, rot=not a.no_rot, zoom=not a.no_zoom,
                        method=a.method, max_shift=a.max_shift, max_rot_deg=a.max_rot)
    render(a.input, an, warps, a.out, compare=a.compare,
           mask_overscan=not a.keep_overscan)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
