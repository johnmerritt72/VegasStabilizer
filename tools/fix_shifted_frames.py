"""Fix film-scanner captures where the film was not fully advanced.

Sometimes the scanner stops the film short, so the capture shows the film too
low: the frame line sits further down than usual, the bottom of the previous
frame shows above it, and the bottom of the picture may be cut off.  It can be
a single capture ~80 px low, a run of them, or a lasting step down of a few
tens of pixels.

For every capture the script finds the row of the top frame line, following
it from frame to frame, and takes the most common row as correct.  Then:

  * a low capture followed by a capture of the same film frame sitting higher
    is an extra copy and is dropped;
  * every other capture more than TOL px low is moved up to the normal row,
    and the strip this uncovers at the bottom is filled in.  The next capture
    usually holds that strip (above its own frame line: real scanned pixels);
    otherwise it is borrowed from the nearest correctly placed frame.

The source folder is never modified.  The result is a renumbered, gap-free
sequence in a new folder (default <src>/fixed), plus report.csv.

    python fix_shifted_frames.py "L:/Video Projects/Scanner" --dry-run
    python fix_shifted_frames.py "L:/Video Projects/Scanner" --review
"""
import argparse
import csv
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

PROFILE_ROWS = 160       # rows of the half-size image searched for the frame line (320 full)
MIN_ROW = 4              # ignore the very top rows (image border)
TOL = 12                 # px; frames within this of the normal row are left alone
MAX_SHIFT = 160          # px; a frame line further below normal is an edge in the picture
SEARCH = 32              # +/- vertical search for pair matching, quarter size (128 px full)
TWIN = 0.95              # NCC needed to call two captures the same film frame
JUMP = 0.7               # path cost of the frame line jumping between frames
PRIOR = 0.3              # cost of a frame line away from the normal row


# ---------------------------------------------------------------- measurement

def analyse(path):
    """Frame-line edge profile of the top of the frame and a small grey image."""
    im = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if im is None:
        return None, None
    top = cv2.blur(im[:PROFILE_ROWS].astype(np.float32), (9, 1))[:, 20:-40]
    d = np.abs(top[4:] - top[:-4]).max(axis=2)
    # A frame line is a discontinuity across (nearly) the whole width; the 30th
    # percentile over columns ignores edges in the picture that are only local.
    prof = np.percentile(d, 30, axis=1)
    small = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5,
                       interpolation=cv2.INTER_AREA)
    return prof, small


def prof_rows(n):
    return (np.arange(n) + 2) * 2          # profile index -> full-size row


def shift_scores(a, b):
    """NCC of b against a for each vertical shift d (content moved down by d
    from a to b, quarter size), maximised over a small horizontal range."""
    h, w = a.shape
    t0, t1, c0, c1 = SEARCH + 2, h - SEARCH - 2, 30, w - 30
    tmpl = b[t0:t1, c0:c1]
    search = a[t0 - SEARCH:t1 + SEARCH, c0 - 6:c1 + 6]
    if tmpl.std() < 2 or search.std() < 2:
        return None
    prof = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED).max(axis=1)
    return SEARCH - np.arange(len(prof)), prof


def score_near(sc, d, tol=4):
    if sc is None:
        return float("nan")
    ds, prof = sc
    m = np.abs(ds - d) <= tol
    return float(prof[m].max()) if m.any() else float("nan")


def candidates(v, rows, ref, k=4, sep=8):
    """Up to k strongest edge rows (non-maximum suppressed) no lower than
    MAX_SHIFT below ref, plus the strongest row near ref so the normal
    position is always a candidate."""
    picked = []
    for j in np.argsort(v)[::-1]:
        if rows[j] < MIN_ROW or rows[j] > ref + MAX_SHIFT:
            continue
        if all(abs(rows[j] - rows[q]) > sep for q in picked):
            picked.append(j)
            if len(picked) == k:
                break
    if all(abs(rows[q] - ref) > TOL for q in picked):
        m = np.abs(rows - ref) <= TOL
        picked.append(int(np.flatnonzero(m)[np.argmax(v[m])]))
    return [(int(rows[j]), float(v[j])) for j in picked]


# ---------------------------------------------------------------- frame-line path

def track(cands, pairs, ref):
    """Pick one candidate row per frame (Viterbi): strong edges, a frame line
    that stays put unless the evidence says it moved, and consecutive pictures
    that agree with any move."""
    N = len(cands)
    emis = []
    for c in cands:
        vmax = max(v for _, v in c)
        emis.append(np.array([-np.log((v + 0.5) / (vmax + 0.5)) + (PRIOR if abs(r - ref) > TOL else 0.0)
                              for r, v in c]))
    cost = emis[0].copy()
    back = [None]
    for i in range(1, N):
        ra = np.array([r for r, _ in cands[i - 1]])
        rb = np.array([r for r, _ in cands[i]])
        delta = rb[None, :] - ra[:, None]
        trans = np.where(np.abs(delta) > 8, JUMP, 0.0)
        sc = pairs[i - 1]
        if sc is not None:
            s = np.vectorize(lambda dd: score_near(sc, dd / 4))(delta)
            top = np.nanmax(s) if np.isfinite(s).any() else 0.0
            trans = trans + np.where(np.isfinite(s), 5.0 * np.minimum(top - s, 0.3), 0.0)
        tot = cost[:, None] + trans
        back.append(np.argmin(tot, axis=0))
        cost = tot.min(axis=0) + emis[i]
    pick = [0] * N
    pick[-1] = int(np.argmin(cost))
    for i in range(N - 1, 0, -1):
        pick[i - 1] = int(back[i][pick[i]])
    return [cands[i][pick[i]] for i in range(N)]


# ---------------------------------------------------------------- repair

def fill_from_next(out, nxt, d, line_next, B=40):
    """Register the strip just above the gap in `out` against the next capture,
    above its frame line, where this frame's bottom shows.  Returns (y_offset,
    dx, score): next-capture row r lands on output row r + y_offset."""
    h, w = out.shape[:2]
    stop = min(h, line_next + 6)          # the overlap must lie above its frame line
    if stop - B < 4:
        return None, 0, -1.0
    tmpl = cv2.cvtColor(out[h - d - B:h - d, 60:w - 60], cv2.COLOR_BGR2GRAY)
    ng = cv2.cvtColor(nxt, cv2.COLOR_BGR2GRAY)
    r = cv2.matchTemplate(ng[:stop, 48:w - 48], tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    return (h - d - B) - loc[1], 12 - loc[0], score


def composite(out, src, d, y_off, dx, feather=24):
    """Fill rows [h-d, h) of out from src placed at (dx, y_off), with brightness
    matched and a feathered seam over the rows just above the gap."""
    h, w = out.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, y_off]])
    s = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    ov = slice(h - d - feather, h - d)
    gain = (out[ov].reshape(-1, 3).mean(0) + 1) / (s[ov].reshape(-1, 3).mean(0) + 1)
    s = s * np.clip(gain, 0.7, 1.4)
    a = np.ones((h, 1, 1), np.float32)
    a[h - d:] = 0
    a[h - d - feather:h - d, 0, 0] = np.linspace(1, 0, feather)
    return np.clip(out.astype(np.float32) * a + s * (1 - a), 0, 255).astype(np.uint8)


def fill_from_neighbour(out, nb, d, band=160):
    """Fallback: borrow the bottom strip from a correctly placed neighbouring
    frame aligned on the band above the gap."""
    h, w = out.shape[:2]
    tmpl = cv2.cvtColor(out[h - d - band:h - d, 40:w - 40], cv2.COLOR_BGR2GRAY)
    ng = cv2.cvtColor(nb, cv2.COLOR_BGR2GRAY)
    y_lo = max(0, h - d - band - 40)
    r = cv2.matchTemplate(ng[y_lo:], tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    ox, oy = loc[0] - 40, loc[1] + y_lo - (h - d - band)
    return composite(out, nb, d, -oy, -ox), score


def moved_up(img, d):
    out = np.zeros_like(img)
    out[:img.shape[0] - d] = img[d:]
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder holding the frameA#####.jpg captures")
    ap.add_argument("--out", help="output folder (default: <src>/fixed)")
    ap.add_argument("--prefix", default="frameA")
    ap.add_argument("--dry-run", action="store_true", help="classify and report only")
    ap.add_argument("--review", action="store_true", help="write before/after images of repaired frames")
    args = ap.parse_args()

    pat = re.compile(re.escape(args.prefix) + r"(\d+)\.jpg$", re.I)
    files = sorted((int(m.group(1)), f) for f in os.listdir(args.src)
                   if (m := pat.match(f)) and os.path.isfile(os.path.join(args.src, f)))
    if not files:
        sys.exit("no frames found")
    nums = [n for n, _ in files]
    paths = [os.path.join(args.src, f) for _, f in files]
    N = len(paths)
    width = max(5, len(str(nums[-1])))
    print(f"{N} frames, {nums[0]}..{nums[-1]}")

    print("reading...", flush=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(analyse, paths))
    bad = [nums[i] for i, (p, _) in enumerate(res) if p is None]
    if bad:
        sys.exit(f"unreadable: {bad[:10]}")
    small = [s for _, s in res]
    rows = prof_rows(len(res[0][0]))
    vals = [np.maximum(p - np.median(p), 0) for p, _ in res]
    with ThreadPoolExecutor(8) as ex:
        pairs = list(ex.map(lambda i: shift_scores(small[i], small[i + 1]), range(N - 1)))

    # --- the normal frame-line row: most common strongest edge ---------------
    pk_row = np.array([rows[np.argmax(np.where(rows >= MIN_ROW, v, -1))] for v in vals])
    pk_val = np.array([v[rows >= MIN_ROW].max() for v in vals])
    clear = pk_val >= max(1.0, 0.3 * np.median(pk_val))
    hist = np.bincount(pk_row[clear] // 4, minlength=rows[-1] // 4 + 2).astype(float)
    hist = np.convolve(hist, [1, 2, 1], mode="same")
    ref = int(np.median([r for r in pk_row[clear] if abs(r // 4 - np.argmax(hist)) <= 3]))
    print(f"frame line normally at row ~{ref}")

    # --- follow the frame line through the reel ------------------------------
    cands = [candidates(v, rows, ref) for v in vals]
    path = track(cands, pairs, ref)
    line = np.array([r for r, _ in path])
    strength = np.array([v for _, v in path])
    near = np.abs(line - ref) <= TOL
    ref_val = np.array([v[np.abs(rows - ref) <= TOL].max() for v in vals])

    report, shift = [], np.zeros(N, dtype=int)
    for i in range(N):
        lo, hi = max(0, i - 150), min(N, i + 150)
        local = line[lo:hi][near[lo:hi]]
        rref = int(np.median(local)) if len(local) else ref
        shift[i] = line[i] - rref
        r = dict(frame=nums[i], file=os.path.basename(paths[i]), line_row=int(line[i]), normal_row=rref,
                 shift_px=int(shift[i]), state="ok", action="keep", note="")
        if shift[i] > TOL:
            if ref_val[i] >= 0.5 * strength[i]:
                r["note"] = "edges at both the normal and a lower row; left as is - check"
            else:
                r["state"] = "low"
        elif shift[i] < -TOL:
            r["state"] = "high"
            r["note"] = "frame line higher than usual; left as is"
        report.append(r)
    low = np.array([r["state"] == "low" for r in report])

    for i in np.flatnonzero(low):
        dd = shift[i] - shift[i + 1] if i + 1 < N else 0
        if dd >= 40 and score_near(pairs[i], -dd / 4, 5) >= TWIN:
            report[i]["action"] = "drop (same film frame as next)"
        else:
            report[i]["action"] = "repair"

    # Captures matching neither neighbour while the neighbours match each other:
    # flash frames at shot starts, or a badly misplaced film.  Kept; listed for review.
    pk = lambda sc: -1.0 if sc is None else float(sc[1].max())
    for i in range(1, N - 1):
        if pk(pairs[i - 1]) < 0.6 and pk(pairs[i]) < 0.6:
            if pk(shift_scores(small[i - 1], small[i + 1])) > 0.8:
                report[i]["note"] = "matches neither neighbour (flash frame or misframed?) - check"

    keep = [i for i in range(N) if not report[i]["action"].startswith("drop")]
    rep = [i for i in range(N) if report[i]["action"] == "repair"]
    print(f"{N - int(low.sum())} correctly placed, {int(low.sum())} low: "
          f"drop {N - len(keep)} extra copies, repair {len(rep)}")
    # summarise runs instead of listing thousands of lines
    i = 0
    while i < N:
        r = report[i]
        if r["state"] == "low" or r["note"]:
            j = i
            while (j + 1 < N and report[j + 1]["action"] == r["action"] and report[j + 1]["note"] == r["note"]
                   and report[j + 1]["state"] == r["state"]):
                j += 1
            span = f"{nums[i]}" if j == i else f"{nums[i]}-{nums[j]} ({j - i + 1} frames)"
            sh = shift[i:j + 1]
            extra = f", {sh.min()}..{sh.max()} px low" if r["state"] == "low" else ""
            print(f"  {span}: {r['action']}{extra}" + (f"  [{r['note']}]" if r["note"] else ""))
            i = j + 1
        else:
            i += 1

    out_dir = args.out or os.path.join(args.src, "fixed")
    os.makedirs(out_dir, exist_ok=True)

    if not args.dry_run:
        # Register each repair against the next capture first, so the frame
        # pitch from confident matches can stand in where the picture is plain.
        plans, pitches = {}, []
        for i in rep:
            if i + 1 < N:
                img = cv2.imread(paths[i])
                y_off, dx, sc = fill_from_next(moved_up(img, shift[i]), cv2.imread(paths[i + 1]),
                                               int(shift[i]), int(line[i + 1]))
                plans[i] = (y_off, dx, sc)
                if sc >= 0.6:
                    pitches.append(y_off + shift[i + 1])
        pitch = int(np.median(pitches)) if pitches else None

        if args.review:
            os.makedirs(os.path.join(out_dir, "review"), exist_ok=True)
        prev_out = None
        for k, i in enumerate(keep):
            name = f"{args.prefix}{nums[0] + k:0{width}d}.jpg"
            dst = os.path.join(out_dir, name)
            report[i]["output"] = name
            if report[i]["action"] != "repair":
                shutil.copy2(paths[i], dst)
                prev_out = None
            else:
                d = int(shift[i])
                img = cv2.imread(paths[i])
                h = img.shape[0]
                out = moved_up(img, d)
                y_off, dx, sc = plans.get(i, (None, 0, -1.0))
                how = f"match {sc:.2f}"
                if sc < 0.6 and pitch is not None and i + 1 < N:
                    y_off, dx, how = pitch - shift[i + 1], 0, "frame pitch"
                if y_off is not None and (h - d - 24) - y_off >= 0:
                    res_img = composite(out, cv2.imread(paths[i + 1]), d, y_off, dx)
                    src = f"from next capture {nums[i + 1]} ({how})"
                else:
                    # nearest correctly placed frame on each side; keep the better fit
                    before = next((j for j in range(i - 1, -1, -1) if not low[j]), None)
                    after = next((j for j in range(i + 1, N) if not low[j]), None)
                    best = (out, 0.0, "nothing")
                    for nb in (before, after):
                        if nb is not None and abs(nb - i) <= 10:
                            cand, s = fill_from_neighbour(out, cv2.imread(paths[nb]), d)
                            if s > best[1]:
                                best = (cand, s, f"frame {nums[nb]}")
                    if prev_out is not None:      # the previous frame as already written
                        cand, s = fill_from_neighbour(out, prev_out, d)
                        if s > best[1]:
                            best = (cand, s, f"the corrected previous frame")
                    res_img, sc, what = best
                    src = f"borrowed from {what} (match {sc:.2f})"
                cv2.imwrite(dst, res_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                prev_out = res_img
                report[i]["action"] = f"repair: moved up {d} px, bottom {src}"
                if args.review:
                    a = cv2.resize(img, None, fx=0.5, fy=0.5)
                    b = cv2.resize(res_img, None, fx=0.5, fy=0.5)
                    cv2.imwrite(os.path.join(out_dir, "review", f"repair_{nums[i]}.jpg"), np.hstack([a, b]))
            if k % 500 == 0:
                print(f"  wrote {k}/{len(keep)}", flush=True)
        print(f"wrote {len(keep)} frames to {out_dir}")

    path_csv = os.path.join(out_dir, "report.csv")
    with open(path_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["frame", "file", "state", "line_row", "normal_row", "shift_px",
                                           "action", "output", "note"], extrasaction="ignore")
        wr.writeheader()
        wr.writerows(report)
    print(f"report: {path_csv}")


if __name__ == "__main__":
    main()
