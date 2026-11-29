"""Vibration trend classification and onset estimation (v2).

Reads an irregularly sampled vibration series and classifies it as
sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data, estimating the onset of any lasting or temporary
change. All level work is in log10 amplitude.

Method (polish of the proven v1 entry, same overall method):
- Split active vs inactive-floor readings by the largest log gap.
- Treat isolated floor readings inside active stretches as glitches.
- Noise from the MAD of successive log differences.
- Spikes are checked first (mid-series peak with recovery).
- Lasting changes use the best 21-day split, a fraction-of-change
  onset with a no-decay check, refined by a robust tangent
  extrapolation for rises and a midpoint crossing for steps.
- Baseline comes from the first quarter of the span so an early
  change does not contaminate it.
- Rule C: a clear upward departure only at the very end is
  insufficient_data.

v2 change (the only change vs v1): in the candidate validation, a
rise candidate whose 21-day percentile separation fails gets a
second chance with a median-based separation test, but only when
the tangent onset sits at least 5 days before the fraction onset
(i.e. the fraction onset was clearly late, a slow rise). Slow rises
separate too little over 21 days for the strict p10(post) >
p75(pre) test, so their good tangent onsets were rejected and the
code fell back to the late fraction onset (or insufficient_data).
The median test still rejects pure noise, and the 5-day shift guard
keeps a fraction onset that is already accurate from being displaced
by a tangent that merely overshoots a few days early on clean data.

Python 3.13, standard library only. Deterministic.
"""
import bisect
import json
import math
import os
import statistics
import sys


class SortedWindow:
    """A multiset of numbers kept sorted, with an O(1) median.

    Used to turn the sliding-window medians (rolling profile, peak
    scan, best-split scan) from O(n) scans per point into O(n) total
    work, so a 30,000-reading series still finishes well inside the
    1.2 s case cap. The median matches statistics.median exactly.
    """

    __slots__ = ("vals",)

    def __init__(self):
        self.vals = []

    def add(self, x):
        bisect.insort(self.vals, x)

    def remove(self, x):
        i = bisect.bisect_left(self.vals, x)
        if i < len(self.vals) and self.vals[i] == x:
            del self.vals[i]

    def __len__(self):
        return len(self.vals)

    def median(self):
        v = self.vals
        n = len(v)
        if n == 0:
            return float("nan")
        if n % 2 == 1:
            return v[n // 2]
        return (v[n // 2 - 1] + v[n // 2]) / 2.0


def med(a):
    return statistics.median(a) if a else float("nan")


def pct(a, q):
    if not a:
        return float("nan")
    s = sorted(a)
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def mad(a):
    m = med(a)
    return med([abs(x - m) for x in a])


def floor_threshold(vals):
    """Return the amplitude threshold; readings below it are floor/inactive."""
    lv = sorted(math.log10(v) for v in vals if v > 0)
    n = len(lv)
    if n < 4:
        return 0.2
    gaps = []
    for i in range(n - 1):
        g = lv[i + 1] - lv[i]
        if g >= 0.3 and i < int(0.7 * n):
            gaps.append((g, i))
    gaps.sort(reverse=True)
    for g, i in gaps:
        low_max = 10 ** lv[i]
        if low_max < 0.2:
            return math.sqrt((10 ** lv[i]) * (10 ** lv[i + 1]))
    return 0.2


def run3(y, i, thr):
    return i + 2 < len(y) and y[i] > thr and y[i + 1] > thr and y[i + 2] > thr


def classify(t, v, debug=False):
    n = len(t)
    thr = floor_threshold(v)
    value_active = [vv >= thr for vv in v]
    # Glitch: an isolated floor reading inside a long active stretch
    # (no other floor reading within +-7 days and >=4 active readings
    # within +-7 days) counts as active for the count series.
    # Prefix sums over the time-sorted series make the +-7 day counts
    # O(log n) per floor reading instead of a full rescan.
    pref_floor = [0] * (n + 1)
    pref_act = [0] * (n + 1)
    for i in range(n):
        pref_floor[i + 1] = pref_floor[i] + (0 if value_active[i] else 1)
        pref_act[i + 1] = pref_act[i] + (1 if value_active[i] else 0)
    act = list(value_active)
    for i in range(n):
        if not value_active[i]:
            lo = bisect.bisect_left(t, t[i] - 7)
            hi = bisect.bisect_right(t, t[i] + 7)
            n_floor = pref_floor[hi] - pref_floor[lo]
            n_act = pref_act[hi] - pref_act[lo]
            if n_floor <= 1 and n_act >= 4:
                act[i] = True
    # Count series (value-active + glitches) for rules A/B and confirmation.
    C = [(t[i], v[i]) for i in range(n) if act[i]]
    # Level series (value-active only) for all level/profile/onset work.
    A = [(t[i], v[i]) for i in range(n) if value_active[i]]
    mC = len(C)
    if mC < 15:
        return "insufficient_data", None
    tC0, tC1 = C[0][0], C[-1][0]
    if tC1 - tC0 < 14:
        return "insufficient_data", None
    m = len(A)
    if m < 10:
        return "insufficient_data", None
    ta = [a[0] for a in A]
    va = [a[1] for a in A]
    span = ta[-1] - ta[0]
    y = [math.log10(x) for x in va]
    diffs = [y[i + 1] - y[i] for i in range(m - 1)]
    sigma = 1.4826 * mad(diffs) / math.sqrt(2) if diffs else 0.0
    if sigma != sigma:
        sigma = 0.0
    D = max(0.055, 2.5 * sigma)
    # Rolling median profile +-5d, min 3 readings. Sliding window over
    # the time-sorted series: each reading enters and leaves once, so
    # this is O(n) total instead of a full rescan per point.
    s = []
    win = SortedWindow()
    wlo = 0
    whi = 0
    for i in range(m):
        while whi < m and ta[whi] - ta[i] <= 5:
            win.add(y[whi])
            whi += 1
        while wlo < m and ta[i] - ta[wlo] > 5:
            win.remove(y[wlo])
            wlo += 1
        if len(win) >= 3:
            s.append(win.median())
        else:
            # Fallback: the 3 readings nearest in time (they are among
            # the 5 neighbouring indices, since times are sorted).
            cand_idx = [j for j in (i - 2, i - 1, i, i + 1, i + 2) if 0 <= j < m]
            cand_idx.sort(key=lambda j: abs(ta[j] - ta[i]))
            w = [y[j] for j in cand_idx[:3]]
            s.append(med(w))
    t0, t1 = ta[0], ta[-1]
    quarter = t0 + 0.25 * span
    early_s = [s[i] for i in range(m) if ta[i] <= quarter]
    B = med(early_s)
    late_s = [s[i] for i in range(m) if ta[i] >= t1 - 0.2 * span]
    E = med(late_s)
    peak = -1e18
    peak_i = -1
    # Forward sliding window [ta[i], ta[i]+3] for the 3-day medians.
    pwin = SortedWindow()
    plo = 0
    phi = 0
    for i in range(m):
        while phi < m and ta[phi] <= ta[i] + 3:
            pwin.add(y[phi])
            phi += 1
        while plo < m and ta[plo] < ta[i]:
            pwin.remove(y[plo])
            plo += 1
        if len(pwin) >= 2:
            mm = pwin.median()
            if mm > peak:
                peak = mm
                peak_i = i
    if debug:
        print(
            f"  thr={thr:.3f} nC={mC} nA={m} sigma={sigma:.4f} D={D:.4f} "
            f"B={B:.3f} E={E:.3f} E-B={E - B:.3f} peak={peak:.3f}@{ta[peak_i]:.1f} "
            f"peak-E={peak - E:.3f} 3sig={3 * sigma:.3f}"
        )
    # ---- spike check first (peak must sit in the middle, with recovery) ----
    if peak_i >= 0 and ta[peak_i] < t1 - 14 and peak - E > max(0.15, 3 * sigma) and peak - B > D:
        mid = (B + peak) / 2
        onset = None
        oi = None
        for i in range(max(0, peak_i - 30), m - 2):
            if run3(y, i, mid):
                # Substance: at least 4 readings clearly above baseline
                # within a week of the onset (a 3-reading glitch cluster
                # is not a genuine multi-reading spike).
                cnt_thr = B + 0.35 * (peak - B)
                cnt = sum(1 for j in range(m) if ta[i] <= ta[j] <= ta[i] + 7 and y[j] > cnt_thr)
                if cnt >= 4:
                    onset = ta[i]
                    oi = i
                    break
        if debug:
            print(f"  spike: mid={mid:.3f} onset={onset}")
        if onset is not None:
            pre = [j for j in range(mC) if C[j][0] < onset]
            post = [j for j in range(mC) if C[j][0] >= onset]
            pre_span = (C[pre[-1]][0] - C[pre[0]][0]) if len(pre) >= 2 else 0
            post_span = (C[post[-1]][0] - C[post[0]][0]) if len(post) >= 2 else 0
            rec_ok = (E - B) < max(0.12, 2.5 * sigma) and (E - B) < 0.4 * (peak - B)
            gap_before = (onset - ta[oi - 1]) if oi > 0 else 0
            if debug:
                print(
                    f"  spike confirm: pre={len(pre)}/{pre_span:.1f} "
                    f"post={len(post)}/{post_span:.1f} rec_ok={rec_ok} "
                    f"gap_before={gap_before:.2f}"
                )
            if len(pre) >= 6 and pre_span >= 10 and len(post) >= 7 and post_span >= 14 and rec_ok:
                if gap_before > 10:
                    back = None
                    for j in range(oi, m):
                        if s[j] < B + 0.5 * (peak - B):
                            back = ta[j]
                            break
                    if back is not None and back - onset < 5:
                        pass
                    else:
                        return "spike_recovery", onset
                else:
                    return "spike_recovery", onset
    # ---- lasting change ----
    if E - B >= D:
        # Best 21-day split. Two sliding windows (pre: [ta[k]-21, ta[k]),
        # post: (ta[k], ta[k]+21]) maintained incrementally: each reading
        # enters and leaves each window once, so this is O(n) total.
        best = None
        pre = SortedWindow()
        post = SortedWindow()
        pre_lo = 0
        pre_hi = 0
        post_lo = 1
        post_hi = 1
        for k in range(m):
            plo_k = bisect.bisect_left(ta, ta[k] - 21, 0, k)
            phi_k = bisect.bisect_right(ta, ta[k] + 21, k + 1, m)
            while pre_lo < plo_k:
                pre.remove(y[pre_lo])
                pre_lo += 1
            while pre_hi < k:
                pre.add(y[pre_hi])
                pre_hi += 1
            while post_lo < k + 1:
                post.remove(y[post_lo])
                post_lo += 1
            while post_hi < phi_k:
                post.add(y[post_hi])
                post_hi += 1
            if len(pre) >= 4 and len(post) >= 4:
                sh = post.median() - pre.median()
                if best is None or sh > best[0]:
                    best = (sh, k)
        if debug:
            print(f"  lasting: best shift={None if best is None else (round(best[0], 3), round(ta[best[1]], 2))}")
        if best is not None and best[0] >= D:
            sh, k = best
            tk = ta[k]
            mid = (B + E) / 2
            onset_mid = None
            oi = None
            lo_i = max(0, k - 40)
            for i in range(lo_i, m - 2):
                if ta[i] < tk - 21:
                    continue
                if run3(y, i, mid):
                    onset_mid = ta[i]
                    oi = i
                    break
            if onset_mid is None:
                onset_mid = tk
                oi = k
            le = [y[j] for j in range(m) if onset_mid <= ta[j] <= onset_mid + 7]
            ll = [y[j] for j in range(m) if ta[j] >= t1 - 7]
            d_early_late = (med(ll) - med(le)) if le and ll else 0
            # Rise vs step: estimate onset by the fraction method, then
            # compare the level in the first third vs the last third
            # after that onset.
            onset_est = None
            thr2 = B + max(0.12 * (E - B), 1.5 * sigma)
            for i in range(m - 2):
                if ta[i] < t0 + 10 or ta[i] > onset_mid:
                    continue
                if run3(y, i, thr2):
                    # No-decay check: the next 5 readings must not fall
                    # back to baseline.
                    nxt = y[i + 3:i + 8]
                    if len(nxt) >= 3 and med(nxt) >= med(y[i:i + 3]) - 2 * sigma:
                        onset_est = ta[i]
                        break
            if onset_est is None:
                onset_est = onset_mid
            t_end = t1
            third = (t_end - onset_est) / 3.0
            lv_first = [y[j] for j in range(m) if onset_est <= ta[j] < onset_est + third]
            lv_last = [y[j] for j in range(m) if ta[j] >= onset_est + 2 * third]
            n_third = max(1, min(len(lv_first), len(lv_last)))
            d_thirds = (med(lv_last) - med(lv_first)) if lv_first and lv_last else 0
            rise_thr = max(0.08, 4 * 1.25 * sigma / math.sqrt(n_third)) if sigma > 0 else 0.08
            is_rise = d_thirds > rise_thr
            if debug:
                print(f"  rise-vs-step: onset_est={onset_est} d_thirds={d_thirds:.3f} rise_thr={rise_thr:.3f}")
            # Candidate onset refined by type.
            if is_rise:
                # Tangent extrapolation: robust slope from the medians of
                # the first and last thirds of the early established rise
                # (the end burst is excluded), extrapolated back to baseline.
                cand = None
                w = [(ta[q], y[q]) for q in range(m) if onset_est <= ta[q] <= onset_est + 15 and ta[q] <= t1 - 2]
                if len(w) >= 6:
                    t_lo = onset_est
                    t_hi = min(onset_est + 15, t1 - 2)
                    mid = (t_lo + t_hi) / 2.0
                    first = [p for p in w if p[0] <= mid]
                    last = [p for p in w if p[0] > mid]
                    if len(first) >= 2 and len(last) >= 2:
                        lv1 = med([p[1] for p in first])
                        lv2 = med([p[1] for p in last])
                        t1m = med([p[0] for p in first])
                        t2m = med([p[0] for p in last])
                        if t2m > t1m and lv2 > lv1:
                            slope = (lv2 - lv1) / (t2m - t1m)
                            t_ext = t1m - (lv1 - B) / slope
                            if t0 + 10 <= t_ext <= onset_est:
                                cand = t_ext
                if cand is None:
                    cand = onset_est
            else:
                post_w0 = [y[j] for j in range(m) if onset_est <= ta[j] <= onset_est + 21]
                post_level = med(post_w0) if post_w0 else E
                mid2 = (B + post_level) / 2
                cand = None
                for i in range(m - 2):
                    if ta[i] < onset_est - 10:
                        continue
                    if run3(y, i, mid2):
                        nxt = y[i + 3:i + 8]
                        if len(nxt) >= 3 and med(nxt) >= med(y[i:i + 3]) - 2 * sigma:
                            cand = ta[i]
                            break
                if cand is None:
                    cand = onset_est
            # Try candidates in order (refined first, then the fraction onset).
            cands = []
            for c in (cand, onset_est):
                if c is not None and c not in cands:
                    cands.append(c)
            chosen = None
            for cand in cands:
                pre_w = [y[j] for j in range(m) if cand - 21 <= ta[j] < cand]
                post_w = [y[j] for j in range(m) if cand <= ta[j] <= cand + 21]
                sep_ok = True
                if len(pre_w) >= 4 and len(post_w) >= 4:
                    sep_ok = pct(post_w, 0.10) > pct(pre_w, 0.75)
                if not sep_ok and is_rise and (onset_est - cand) >= 5:
                    # v2: median-based rescue for slow rises. A slow rise
                    # separates too little over 21 days for the strict
                    # p10(post) > p75(pre) test, so its good tangent onset
                    # was rejected and the code fell back to the late
                    # fraction onset (or insufficient_data). The median of
                    # the post window (the typical level after the onset)
                    # already exceeds the high end of the pre window for a
                    # real slow rise, while pure noise still fails it.
                    # The rescue only runs when the tangent moves the onset
                    # back by at least 5 days, i.e. the fraction onset was
                    # clearly late; a fraction onset that is already
                    # accurate is never displaced by a tangent that merely
                    # overshoots a few days early on clean data.
                    sep_ok = med(post_w) > pct(pre_w, 0.75)
                pre = [j for j in range(mC) if C[j][0] < cand]
                post = [j for j in range(mC) if C[j][0] >= cand]
                pre_span = (C[pre[-1]][0] - C[pre[0]][0]) if len(pre) >= 2 else 0
                post_span = (C[post[-1]][0] - C[post[0]][0]) if len(post) >= 2 else 0
                if debug:
                    print(
                        f"  lasting: cand={cand} is_rise={is_rise} sep_ok={sep_ok} "
                        f"pre={len(pre)}/{pre_span:.1f} post={len(post)}/{post_span:.1f}"
                    )
                if len(pre) >= 6 and pre_span >= 10 and len(post) >= 7 and post_span >= 14 and sep_ok:
                    chosen = cand
                    break
            if chosen is not None:
                return ("sustained_rise" if is_rise else "step_stable"), chosen
            # No candidate confirmed: use the last candidate's counts.
            cand = cands[-1]
            pre = [j for j in range(mC) if C[j][0] < cand]
            post = [j for j in range(mC) if C[j][0] >= cand]
            pre_span = (C[pre[-1]][0] - C[pre[0]][0]) if len(pre) >= 2 else 0
            post_span = (C[post[-1]][0] - C[post[0]][0]) if len(post) >= 2 else 0
            if len(post) <= 5 and post_span < 7:
                return "insufficient_data", None
            if len(pre) < 6 or pre_span < 10:
                return "no_change", None
            return "insufficient_data", None
    # ---- rule C: clear upward departure only at the very end ----
    tail_thr = B + max(0.12, 2.5 * sigma)
    for kk in range(2, 6):
        if m < kk + 1:
            break
        tail = y[m - kk:]
        if med(tail) > tail_thr:
            t_first_tail = ta[m - kk]
            t_last_pre = ta[m - kk - 1]
            midpt = (t_last_pre + t_first_tail) / 2.0
            if t1 - midpt < 7 and (t_first_tail - t_last_pre) <= 7:
                if debug:
                    print(f"  rule C: tail k={kk} med={med(tail):.3f} thr={tail_thr:.3f} tail_time={t1 - midpt:.2f}")
                return "insufficient_data", None
    return "no_change", None


def process_case(data):
    """Classify one parsed input object; never raises."""
    try:
        t = data.get("timestamps")
        v = data.get("values")
        if not isinstance(t, list) or not isinstance(v, list):
            return "insufficient_data", None
        if len(t) != len(v) or len(t) < 4:
            return "insufficient_data", None
        if any((not isinstance(x, (int, float))) or x != x or x in (float("inf"), float("-inf")) for x in t):
            return "insufficient_data", None
        if any((not isinstance(x, (int, float))) or x != x or x in (float("inf"), float("-inf")) or x <= 0 for x in v):
            return "insufficient_data", None
        if any(t[i + 1] <= t[i] for i in range(len(t) - 1)):
            return "insufficient_data", None
        return classify([float(x) for x in t], [float(x) for x in v])
    except Exception:
        return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except Exception:
        names = []
    if not names:
        # No case mounted; nothing to do.
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                line = fh.read().strip()
            data = json.loads(line) if line else {}
        except Exception:
            data = {}
        label, onset = process_case(data)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
