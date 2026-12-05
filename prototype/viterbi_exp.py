"""Experiment: choose each frame's motion among RANSAC candidates jointly over
time (Viterbi), instead of greedily per frame.

  python viterbi_exp.py collect   # gathers candidates for both gray formulas
  python viterbi_exp.py solve     # runs the selection with a few weightings
"""
import os
import pickle
import sys

import cv2
import numpy as np

import stabilize as S

SCR = os.environ.get("FS_SCRATCH", os.path.join(os.environ.get("TEMP", "."), "fs_scratch"))
SRC = "../samples/Sample8mmClip.mp4"


def gray601(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def gray121(f):
    x = f.astype(np.float32)
    return np.clip(np.round((x[..., 0] + 2 * x[..., 1] + x[..., 2]) * 0.25), 0, 255).astype(np.uint8)


def candidates(prev_g, cur_g, rect, center, max_models=3):
    """All sequential-RANSAC models: list of (params at tracking res, inliers, cells)."""
    pts = S.grid_features(prev_g, rect)
    if pts is None or len(pts) < 12:
        return []
    lk = dict(winSize=(25, 25), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, cur_g, pts, None, **lk)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_g, prev_g, nxt, None, **lk)
    fb = np.linalg.norm(pts - back, axis=2).ravel()
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.7)
    a_all = pts[good].reshape(-1, 2)
    b_all = nxt[good].reshape(-1, 2)
    cells_all = S.cells_of(a_all, rect)
    a_c, b_c = a_all - center, b_all - center
    remaining = np.ones(len(a_all), bool)
    out = []
    for _ in range(max_models):
        if remaining.sum() < 12:
            break
        idx = np.where(remaining)[0]
        m, inl = cv2.estimateAffinePartial2D(a_c[idx], b_c[idx], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=3000,
                                             confidence=0.999)
        if m is None:
            break
        inl = idx[inl.ravel() == 1]
        if len(inl) < 10:
            break
        remaining[inl] = False
        out.append((np.vstack([m, [0, 0, 1]]), len(inl), len(np.unique(cells_all[inl]))))
    return out


def collect(gray_fn, scale=0.5):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    frames = []
    gmax = None
    for f, fps in S.read_frames(SRC):
        g = gray_fn(f)
        gmax = g.copy() if gmax is None else np.maximum(gmax, g)
        frames.append(cv2.resize(clahe.apply(g), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    x0, y0, x1, y1 = S.detect_aperture(gmax)
    mx, my = int((x1 - x0) * 0.06), int((y1 - y0) * 0.06)
    inner_t = tuple(int(v * scale) for v in (x0 + mx, y0 + my, x1 - mx, y1 - my))
    center_t = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32) * scale
    cands = [[]]
    for i in range(1, len(frames)):
        c = candidates(frames[i - 1], frames[i], inner_t, center_t)
        # back to full-res px
        c = [(S.to_params(np.array([[m[0, 0], m[0, 1], m[0, 2] / scale],
                                    [m[1, 0], m[1, 1], m[1, 2] / scale], [0, 0, 1]])), n, cov)
             for m, n, cov in c]
        cands.append(c)
    return cands


def viterbi(cands, cuts, w_cover=1.0, w_motion=1.0, motion_scale=10.0, motion_cap=4.0,
            min_inl=15, min_cells=5):
    """Pick one candidate per frame. Cost = -w_cover*cells + w_motion*change, where
    change = min(|dt|/motion_scale + |da|/0.5deg, motion_cap) between consecutive
    chosen motions (the capped penalty lets the camera really jerk if the
    evidence is strong). Frames without a valid candidate get None."""
    n = len(cands)
    choice = [None] * n
    cutset = set(cuts)
    seg_bounds = sorted(cutset) + [n]
    for a, b in zip(seg_bounds[:-1], seg_bounds[1:]):
        frames = list(range(a + 1, b))
        states = []
        for i in frames:
            v = [k for k, (p, inl, cov) in enumerate(cands[i]) if inl >= min_inl and cov >= min_cells]
            states.append(v)
        # DP over frames with at least one valid candidate; gaps break smoothness
        prev_states, prev_cost, back = None, None, []
        for t, i in enumerate(frames):
            st = states[t]
            if not st:
                back.append(None)
                prev_states, prev_cost = None, None
                continue
            costs, ptr = [], []
            for k in st:
                p, inl, cov = cands[i][k]
                unary = -w_cover * cov
                if prev_states is None:
                    costs.append(unary)
                    ptr.append(None)
                    continue
                best, arg = None, None
                for j, kk in enumerate(prev_states):
                    q = cands[frames[t - 1]][kk][0]
                    ch = np.hypot(p[0] - q[0], p[1] - q[1]) / motion_scale + abs(p[2] - q[2]) / np.radians(0.5)
                    c = prev_cost[j] + w_motion * min(ch, motion_cap)
                    if best is None or c < best:
                        best, arg = c, j
                costs.append(best + unary)
                ptr.append(arg)
            back.append((st, costs, ptr))
            prev_states, prev_cost = st, costs
        # backtrack each run
        t = len(frames) - 1
        while t >= 0:
            if back[t] is None:
                t -= 1
                continue
            st, costs, ptr = back[t]
            j = int(np.argmin(costs))
            while t >= 0 and back[t] is not None:
                st, costs, ptr = back[t]
                choice[frames[t]] = st[j]
                j = ptr[j]
                t -= 1
                if j is None:
                    break
    return choice


def greedy(cands, min_inl=15, min_cells=5):
    out = [None] * len(cands)
    for i, c in enumerate(cands):
        v = [(cov, k) for k, (p, inl, cov) in enumerate(c) if inl >= min_inl and cov >= min_cells]
        if v:
            out[i] = max(v)[1]
    return out


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        data = {"601": collect(gray601), "121": collect(gray121)}
        pickle.dump(data, open(SCR + "/cands.pkl", "wb"))
        print("collected", {k: len(v) for k, v in data.items()})
    else:
        data = pickle.load(open(SCR + "/cands.pkl", "rb"))
        cuts = [0, 126]
        truth = {27: (25, -5), 28: (20, 5)}  # carpet-spot eyeball estimates
        def motions(cands, choice):
            return [None if c is None else cands[i][c][0] for i, c in enumerate(choice)]
        configs = {"greedy": None}
        for wm in (0.5, 1.0, 2.0):
            for ms in (10.0, 20.0):
                configs[f"viterbi wm={wm} scale={ms}"] = dict(w_motion=wm, motion_scale=ms)
        for name, cfg in configs.items():
            res = {}
            for g, cands in data.items():
                ch = greedy(cands) if cfg is None else viterbi(cands, cuts, **cfg)
                res[g] = motions(cands, ch)
            # agreement between the two gray formulas
            dis = [i for i in range(1, len(res["601"]))
                   if (res["601"][i] is None) != (res["121"][i] is None) or
                   (res["601"][i] is not None and np.hypot(*(res["601"][i][:2] - res["121"][i][:2])) > 3)]
            t = " ".join(f"{i}:" + "/".join(
                "none" if res[g][i] is None else f"({res[g][i][0]:.0f},{res[g][i][1]:.0f})" for g in ("601", "121"))
                for i in (22, 23, 27, 28))
            print(f"{name:28s} disagree {len(dis):3d} frames {dis[:12]}  | {t}")
