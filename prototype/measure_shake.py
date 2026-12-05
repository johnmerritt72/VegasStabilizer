"""Measure residual shake in a video, to compare stabilizers objectively.

shake  = RMS of the high-frequency part of the frame-to-frame motion
         (motion minus its ~0.5 s moving average): jitter / gate weave / tremor.
smooth = RMS of the low-frequency motion: intentional pans that are kept.

Run it on the original, our output and e.g. a Mercalli export of the same clip:
  python measure_shake.py original.mp4 ours.mp4 mercalli.mp4
"""
import sys

import numpy as np

from stabilize import analyze, to_params, gaussian_smooth


def measure(path):
    an = analyze(path)
    P = np.array([to_params(np.array(s)) for s in an["steps"]])
    cuts = set(an["cuts"])
    bounds = sorted(cuts) + [an["n"]]
    hf, lf = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = P[a + 1:b]          # skip the step across the cut itself
        if len(seg) < 10:
            continue
        low = gaussian_smooth(seg, 3.0)
        hf.append(seg - low)
        lf.append(low)
    jerk = [np.diff(l[:, :2], axis=0) for l in lf]
    hf, lf, jerk = np.vstack(hf), np.vstack(lf), np.vstack(jerk)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return dict(
        shake_px=rms(np.hypot(hf[:, 0], hf[:, 1])),
        shake_rot_deg=rms(np.degrees(hf[:, 2])),
        pan_px=rms(np.hypot(lf[:, 0], lf[:, 1])),
        # how abruptly the remaining (kept) camera motion speeds up / slows down
        pan_jerk=rms(np.hypot(jerk[:, 0], jerk[:, 1])),
        cuts=an["cuts"])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = measure(p)
        print(f"{p}\n  shake {r['shake_px']:.2f} px  rot {r['shake_rot_deg']:.3f} deg"
              f"  | pan kept {r['pan_px']:.2f} px/frame  pan jerkiness {r['pan_jerk']:.2f}"
              f"  cuts {r['cuts']}")
