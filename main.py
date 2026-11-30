"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input),
writes {"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.
"""
import bisect
import json
import os
from statistics import median


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    i = (len(sorted_vals) - 1) * p / 100.0
    lo = int(i)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def mad(vals, center=None):
    if not vals:
        return 0.0
    c = median(vals) if center is None else center
    return median([abs(v - c) for v in vals])


def floor_threshold(values):
    """Find the inactive-floor level: the first big relative gap scanning the
    sorted values upward from the bottom. Returns the midpoint of that gap,
    or None when there is no separate floor cluster."""
    s = sorted(values)
    med = median(s)
    for i in range(len(s) - 1):
        nxt = s[i + 1]
        if nxt > med:
            break
        if nxt <= 0:
            continue
        if (nxt - s[i]) > 0.30 * nxt:
            return (s[i] + nxt) / 2.0
    return None


def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    # ---- active readings: exclude low inactive (floor) readings ----
    thr_floor = floor_threshold(values)
    if thr_floor is None:
        active = list(zip(timestamps, values))
    else:
        active = [(t, v) for t, v in zip(timestamps, values) if v > thr_floor]
    # A floor-level reading that is isolated among active readings is a
    # glitch, not an inactive reading: it counts as active. A floor-level
    # reading inside a run of >=2 floor-level readings is inactive.
    if thr_floor is not None:
        is_floor = [v <= thr_floor for v in values]
        fixed = []
        for j, (t, v) in enumerate(zip(timestamps, values)):
            if not is_floor[j]:
                fixed.append((t, v))
            else:
                run = is_floor[j - 1] if j > 0 else False
                run = run or (is_floor[j + 1] if j + 1 < n else False)
                if not run:
                    fixed.append((t, v))  # isolated: glitch, counts active
        active = fixed
    if not active:
        return "insufficient_data", None
    n_act = len(active)
    span_act = active[-1][0] - active[0][0]
    # ---- rules A / B take precedence regardless of shape ----
    if n_act < 15 or span_act < 14.0:
        return "insufficient_data", None

    # ---- de-glitch for trend work (keep full active set for counts) ----
    act_t = [t for t, _ in active]
    act_v = [v for _, v in active]
    clean_t, clean_v = [], []
    w = 4
    for i, v in enumerate(act_v):
        lo = max(0, i - w)
        hi = min(n_act, i + w + 1)
        neigh = act_v[lo:i] + act_v[i + 1:hi]
        if len(neigh) >= 3:
            m = median(neigh)
            s = mad(neigh, m)
            scale = max(s, 1e-9, 0.02 * abs(m))
            if abs(v - m) > 5.0 * scale:
                continue  # glitch: drop from trend series
        clean_t.append(act_t[i])
        clean_v.append(v)
    if len(clean_t) < 8:
        clean_t, clean_v = act_t, act_v

    # ---- binned smoothed baseline (equal-count bins) ----
    m = len(clean_t)
    nb = max(8, min(60, m // 4))
    bins = []
    for b in range(nb):
        s0 = b * m // nb
        s1 = (b + 1) * m // nb
        if s1 <= s0:
            continue
        bins.append((median(clean_t[s0:s1]), median(clean_v[s0:s1])))
    if len(bins) < 4:
        return "no_change", None
    nb = len(bins)
    bval = [v for _, v in bins]
    n0 = max(2, nb // 5)
    L0 = median(bval[:n0])
    diffs = [bval[i + 1] - bval[i] for i in range(nb - 1)]
    sig_b = 1.4826 * mad(diffs) / 1.41421356 if diffs else 0.0
    base = abs(L0)
    thr = max(4.0 * sig_b, 0.15 * base, 1e-9)
    band = max(3.0 * sig_b, 0.05 * base, 1e-9)

    # ---- find first sustained upward departure from L0 ----
    onset_bin = None
    W = max(3, nb // 6)
    for i in range(1, nb):
        post = bval[i:i + W]
        pre = bval[max(0, i - W):i]
        if not post or not pre:
            continue
        if median(post) - L0 > thr and median(post) - median(pre) > 0.7 * thr:
            # sustained? median of the next few bins also above L0
            tail = bval[i:i + 5]
            if median(tail) - L0 > 0.8 * thr:
                onset_bin = i
                break
    if onset_bin is None:
        return "no_change", None

    # ---- refine onset: first sustained crossing of the local plateau ----
    # The plateau just before the clear departure is the right reference:
    # the early baseline may sit lower (slow drift / a cycle), and a search
    # from the series start trips over early transients. Estimate the
    # plateau from a window ending just before the departure, then take the
    # first sustained crossing of plateau + band from that window on.
    t_dep = bins[onset_bin][0]
    span_act = active[-1][0] - active[0][0]
    win_lo = t_dep - 0.15 * span_act
    win_hi = t_dep - 0.02 * span_act
    plat = [(t, v) for t, v in zip(clean_t, clean_v) if win_lo <= t <= win_hi]
    if len(plat) >= 3:
        plateau = median([v for _, v in plat])
        sig_p = 1.4826 * mad([v for _, v in plat], plateau)
    else:
        plateau, sig_p = L0, sig_b
    band_p = max(2.5 * sig_p, 0.05 * abs(plateau), 1e-9)
    onset = t_dep
    for m in range(len(clean_t)):
        if clean_t[m] < win_lo:
            continue
        if clean_v[m] - plateau <= band_p:
            continue
        nxt = clean_v[m:m + 3]
        if len(nxt) >= 2 and median(nxt) - plateau <= band_p:
            continue  # not sustained: a lone wiggle, not the departure
        persp = clean_v[m:m + 5]
        if len(persp) >= 3 and median(persp) - plateau <= band_p:
            continue  # not persistent: a transient, not the departure
        prev = None
        for k in range(m - 1, -1, -1):
            if abs(clean_v[k] - plateau) <= band_p:
                prev = clean_t[k]
                break
        onset = (prev + clean_t[m]) / 2.0 if prev is not None else clean_t[m]
        break
    onset = min(max(onset, active[0][0]), active[-1][0])
    onset_cross = onset

    # ---- kink fit: where a flat pre-level meets the rise ----
    # For a gradual rise the level crossing above dates the onset late, so
    # fit flat-before / linear-after around the clear departure. The kink
    # is only trusted when its post segment genuinely rises (>=5% of the
    # pre level per day); for a step to a plateau or a spike the post
    # segment is flat, and the level crossing above is the better date.
    kink = None
    lo_k = t_dep - 0.10 * span_act
    i0 = bisect.bisect_left(clean_t, lo_k)
    i1 = bisect.bisect_right(clean_t, t_dep)
    for ci in range(i0, i1):
        k = clean_t[ci]
        p0 = bisect.bisect_left(clean_t, k - 0.10 * span_act)
        pre = clean_v[p0:ci]
        q1 = bisect.bisect_right(clean_t, k + 0.15 * span_act)
        post_t = clean_t[ci:q1]
        post_v = clean_v[ci:q1]
        if len(pre) < 3 or len(post_v) < 3:
            continue
        pm = median(pre)
        sse_pre = sum((v - pm) ** 2 for v in pre)
        n_ = len(post_t)
        mx = sum(post_t) / n_
        my = sum(post_v) / n_
        sxx = sum((x - mx) ** 2 for x in post_t)
        if sxx <= 0:
            sse_post = sum((y - my) ** 2 for y in post_v)
            slope = 0.0
        else:
            b = sum((x - mx) * (y - my) for x, y in zip(post_t, post_v)) / sxx
            a = my - b * mx
            sse_post = sum((y - (a + b * x)) ** 2 for x, y in zip(post_t, post_v))
            slope = b
        s = sse_pre + sse_post
        if kink is None or s < kink[0]:
            kink = (s, k, slope, pm)
    if kink is not None and kink[3] and kink[2] / abs(kink[3]) > 0.05:
        onset = min(max(kink[1], active[0][0]), active[-1][0])

    # ---- rule C: clear upward departure only at the very end ----
    elev = [(t, v) for t, v in zip(clean_t, clean_v) if v - L0 > thr]
    tail_elev = [t for t, v in elev if t >= onset]
    pre_dep = [t for t, v in zip(clean_t, clean_v) if t < onset]
    if tail_elev and len(tail_elev) <= 5 and pre_dep:
        # only a tail departure (no earlier confirmed change): check the
        # 2..5 elevated readings and the <7 day window from the midpoint
        first_elev = tail_elev[0]
        last_pre = pre_dep[-1]
        mid = (last_pre + first_elev) / 2.0
        if 2 <= len(tail_elev) <= 5 and (active[-1][0] - mid) < 7.0:
            # make sure there is no earlier departure elsewhere
            return "insufficient_data", None

    # ---- confirmation requirements ----
    pre_act = [t for t, _ in active if t < onset]
    post_act = [t for t, _ in active if t >= onset]
    if len(pre_act) < 6 or (pre_act and pre_act[-1] - pre_act[0] < 10.0):
        return "insufficient_data", None
    if len(post_act) < 7 or (post_act and post_act[-1] - post_act[0] < 14.0):
        return "insufficient_data", None

    # ---- shape of the post-onset trajectory ----
    post_bins = bval[onset_bin:]
    if len(post_bins) >= 3:
        third = max(1, len(post_bins) // 3)
        p1 = median(post_bins[:third])
        p2 = median(post_bins[third:2 * third]) if len(post_bins) >= 2 * third else p1
        p3 = median(post_bins[-third:])
    else:
        p1 = p2 = p3 = post_bins[-1]
    peak = max(post_bins)
    tol = max(3.0 * sig_b, 0.06 * max(abs(p3), 1e-9))
    # spike: ends back near baseline after a clear peak
    if abs(p3 - L0) <= tol and peak - L0 > thr:
        # recovery must be visible in the post-onset active readings
        rec = [v for t, v in zip(clean_t, clean_v)
               if t >= onset and abs(v - L0) <= max(tol, band)]
        peak_seen = any(v - L0 > thr for t, v in zip(clean_t, clean_v) if t >= onset)
        if rec and peak_seen:
            return "spike_recovery", onset
        return "insufficient_data", None
    # mostly recovered (late level well below the peak)
    if p3 - L0 < 0.5 * (peak - L0) and peak - L0 > thr and p3 < p2 - tol:
        return "spike_recovery", onset
    # plateau at the end -> step; still rising -> sustained rise
    if abs(p3 - p2) <= tol:
        return "step_stable", onset
    if p3 > p2 + tol:
        return "sustained_rise", onset
    # falling at the end but not recovered: treat as spike if closer to base
    if p3 - L0 < 0.5 * (peak - L0):
        return "spike_recovery", onset
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
