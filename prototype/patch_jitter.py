"""Independent stability yardstick: follow a fixed patch of static background
(by normalised cross-correlation, no feature tracking) through each video and
measure how much it wobbles around its own smooth path.

  python patch_jitter.py --frames 127 286 --ref 160 --rect 820 60 140 140 a.mp4 b.mp4 ...
"""
import argparse

import cv2
import numpy as np

from stabilize import read_frames


def follow(path, f0, f1, ref_frame, tmpl, search=60, min_score=0.5):
    frames = {}
    for i, (f, _) in enumerate(read_frames(path)):
        if f0 <= i <= f1:
            frames[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if i > f1:
            break
    th, tw = tmpl.shape
    r = cv2.matchTemplate(frames[ref_frame], tmpl, cv2.TM_CCOEFF_NORMED)
    _, _, _, loc = cv2.minMaxLoc(r)
    pos = {ref_frame: (np.array(loc, float), 1.0)}

    def step(order):
        last = np.array(loc, float)
        for i in order:
            g = frames[i]
            x0 = int(max(0, last[0] - search)); y0 = int(max(0, last[1] - search))
            x1 = int(min(g.shape[1], last[0] + tw + search)); y1 = int(min(g.shape[0], last[1] + th + search))
            win = g[y0:y1, x0:x1]
            if win.shape[0] < th or win.shape[1] < tw:
                pos[i] = (last, 0.0)
                continue
            r = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
            _, sc, _, l = cv2.minMaxLoc(r)
            # sub-pixel peak (parabola fit)
            px, py = l
            dx = dy = 0.0
            if 0 < px < r.shape[1] - 1:
                a, b, c = r[py, px - 1], r[py, px], r[py, px + 1]
                dx = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
            if 0 < py < r.shape[0] - 1:
                a, b, c = r[py - 1, px], r[py, px], r[py + 1, px]
                dy = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
            p = np.array([x0 + px + dx, y0 + py + dy])
            pos[i] = (p, sc)
            if sc >= min_score:
                last = p

    step(range(ref_frame + 1, f1 + 1))
    step(range(ref_frame - 1, f0 - 1, -1))
    idx = np.arange(f0, f1 + 1)
    P = np.array([pos[i][0] for i in idx])
    S = np.array([pos[i][1] for i in idx])
    return idx, P, S


def gauss(x, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="reflect")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs=2, type=int, required=True)
    ap.add_argument("--ref", type=int, required=True)
    ap.add_argument("--rect", nargs=4, type=int, required=True)
    ap.add_argument("--template-from", default="../samples/Sample8mmClip.mp4")
    ap.add_argument("videos", nargs="+")
    a = ap.parse_args()
    x, y, w, h = a.rect
    for i, (f, _) in enumerate(read_frames(a.template_from)):
        if i == a.ref:
            tmpl = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w].copy()
            break
    for v in a.videos:
        idx, P, S = follow(v, a.frames[0], a.frames[1], a.ref, tmpl)
        ok = S >= 0.5
        # fill occluded frames by interpolation before smoothing
        Pf = P.copy()
        for j in range(2):
            Pf[~ok, j] = np.interp(idx[~ok], idx[ok], P[ok, j])
        hf = Pf - gauss(Pf, 3.0)
        jit = np.sqrt(np.mean(np.sum(hf[ok] ** 2, 1)))
        spd = np.hypot(*np.diff(Pf, axis=0).T)
        print(f"{v:60s} wobble {jit:5.2f} px | step 95% {np.percentile(spd, 95):5.1f} max {spd.max():5.1f} px"
              f" | patch found {ok.mean() * 100:3.0f}%")


if __name__ == "__main__":
    main()
