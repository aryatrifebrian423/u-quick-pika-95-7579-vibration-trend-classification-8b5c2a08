import json, math, os
from bisect import bisect_left, bisect_right


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def hub(r):
    a = abs(r)
    return 0.5 * r * r if a <= 0.2 else 0.2 * (a - 0.1)


def linefit(pts):
    n = len(pts)
    h = max(1, n // 2)
    t1 = med([p[0] for p in pts[:h]])
    y1 = med([p[1] for p in pts[:h]])
    t2 = med([p[0] for p in pts[h:]])
    y2 = med([p[1] for p in pts[h:]])
    b = (y2 - y1) / (t2 - t1) if t2 > t1 else 0.0
    a = med([p[1] - b * p[0] for p in pts])
    return a, b


def lsfit(pts):
    # Least-squares line, then drop |residual| > 0.25 points and refit
    # once. Median-halves is flattened by multi-day noise wander;
    # least squares over the whole segment recovers the ramp slope.
    if len(pts) < 2:
        return 0.0, 0.0

    def fit(ps):
        n = len(ps)
        mt = sum(p[0] for p in ps) / n
        my = sum(p[1] for p in ps) / n
        sxx = sum((p[0] - mt) ** 2 for p in ps)
        sxy = sum((p[0] - mt) * (p[1] - my) for p in ps)
        b = sxy / sxx if sxx > 0 else 0.0
        return my - b * mt, b

    a, b = fit(pts)
    keep = [p for p in pts if abs(p[1] - (a + b * p[0])) <= 0.25]
    if len(keep) >= 6 and len(keep) < len(pts):
        a, b = fit(keep)
    return a, b


def grid(ct, cy, S):
    pts = [(tt, yy) for tt, yy in zip(ct, cy) if S - 50 <= tt <= S + 50]
    if len(pts) > 400:
        st = (len(pts) + 399) // 400
        pts = pts[::st]
    cands = [tt for tt in ct if S - 35 <= tt <= S + 5]
    if len(cands) > 80:
        st = (len(cands) + 79) // 80
        cands = cands[::st]
    best = None
    for o in cands:
        pre = [p for p in pts if o - 40 <= p[0] < o]
        post = [p for p in pts if o <= p[0] < o + 40]
        if len(pre) < 8 or len(post) < 8:
            continue
        a1, b1 = linefit(pre)
        a2, b2 = linefit(post)
        s = 0.0
        for tt, yy in pre:
            s += hub(yy - (a1 + b1 * tt))
        for tt, yy in post:
            s += hub(yy - (a2 + b2 * tt))
        sc = s / (len(pre) + len(post))
        if best is None or sc < best[1] - 1e-12:
            best = (o, sc)
    return best


def triple(ct, cy, S):
    cn = len(ct)
    fi = next((i for i in range(cn) if ct[i] >= S), cn - 1)
    lo = max(8, fi - 60)
    hi = min(cn - 7, fi + 10)
    for i in range(lo, hi + 1):
        if ct[i] < S - 10 or ct[i] > S + 5:
            continue
        # the 3 confirming readings must be close in time: a floor gap
        # between them (e.g. readings before a gap + transient readings
        # after it) is not a sustained departure
        if ct[i + 2] - ct[i] > 10:
            continue
        j = min(i + 6, cn - 1)
        if ct[j] - ct[i + 1] > 25:
            continue
        pi = med(cy[i - 8:i])
        if (cy[i] > pi + 0.08 and cy[i + 1] > pi + 0.08
                and cy[i + 2] > pi + 0.08
                and med(cy[i + 1:i + 7]) > pi + 0.12):
            return ct[i]
    return None


def refine(ct, cy, r, ft, at):
    # A gradual rise is only clearly visible days after it starts, so
    # the detected onset runs late. Extrapolate the rising trend back
    # to the pre-onset baseline. Only for rises; steps and spikes are
    # abrupt, so their detected onset is already the transition.
    lab, on = r
    if lab != "sustained_rise" or on is None:
        return r
    pre = [(tt, yy) for tt, yy in zip(ct, cy) if tt < on]
    if len(pre) < 6:
        return r
    pb = [yy for tt, yy in pre if on - 40 <= tt < on - 5]
    P = med(pb) if len(pb) >= 6 else med([yy for _, yy in pre[-30:]])
    # early baseline: the level well before the onset (on-40..on-20).
    pe = [yy for tt, yy in pre if on - 40 <= tt < on - 20]
    P_early = med(pe) if len(pe) >= 6 else P
    # baseline for the extrapolation: normally the 40-day baseline P.
    # Only when P is clearly above the early baseline (by > 0.08) has
    # the 40-day window reached into the rise itself (late detection),
    # and the early baseline is the clean one.
    Pb = P_early if (P - P_early) > 0.08 else P
    seg = [(tt, yy) for tt, yy in zip(ct, cy) if on - 5 <= tt <= on + 40]
    if len(seg) < 6:
        return r
    a, b = lsfit(seg)
    if b < 0.008:
        return r
    ts = (Pb - a) / b
    if ts >= on or ts < on - 25:
        return r
    # elevation-follows: right after the extrapolated onset the series
    # must still sit near the early baseline and then climb. Reject
    # only when the level is already far above baseline there AND it
    # did not just jump up at ts (no jump + already elevated = the
    # line crossed an earlier drift, not the rise).
    r1 = [yy for tt, yy in zip(ct, cy) if ts <= tt < ts + 5]
    r2 = [yy for tt, yy in zip(ct, cy) if ts + 5 <= tt < ts + 12]
    r0 = [yy for tt, yy in zip(ct, cy) if ts - 7 <= tt < ts]
    if len(r1) >= 2 and med(r1) > P_early + 0.12:
        # reject only when we can SEE there was no jump at ts (the
        # week before ts is already at the same elevated level). A gap
        # right before ts leaves no readings to judge, so it passes.
        if len(r0) >= 2 and med(r1) - med(r0) < 0.05:
            return r
    if len(r1) >= 2 and len(r2) >= 2 and med(r2) < med(r1) - 0.05:
        return r
    # validate the label at the refined onset without the promptness
    # gate: the refined onset may sit a few days before the rise is
    # visible, so the first 7 days can still read as baseline. The
    # elevation-follows check above already guards this path, and the
    # onset refines a change the caller already confirmed.
    r2 = classify(ct, cy, ts, ft, at, prompt=False)
    if r2 is not None and r2[0] == "sustained_rise":
        return r2
    return r


def solve(t, v):
    n = len(t)
    y = [math.log(max(x, 1e-12)) for x in v]
    # ---- floor / active split ----
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    st = [t[i] for i in order]
    cut = -1
    for i in range(n - 1):
        g = sy[i + 1] - sy[i]
        if g < 0.7 or i + 1 < 2 or n - i - 1 < 5:
            continue
        lm = med(sy[:i + 1])
        um = med(sy[i + 1:])
        if lm > um - 1.2:
            continue
        lo_t = st[:i + 1]
        hi_t = st[i + 1:]
        inter = min(max(lo_t), max(hi_t)) > max(min(lo_t), min(hi_t))
        if inter or (g >= 1.5 and um - lm >= 2.08):
            cut = i
            break
    if cut < 0 and n >= 20:
        q05 = sy[max(0, n // 20 - 1)]
        q50 = med(sy)
        if q05 < q50 - 1.05:
            bg = -1
            bgv = 0.35
            lim = int(0.45 * n)
            for i in range(2, lim):
                g = sy[i + 1] - sy[i]
                if g > bgv:
                    bgv = g
                    bg = i
            if bg >= 0:
                cut = bg
    act = []
    flr = []
    if cut >= 0:
        thr = 0.5 * (sy[cut] + sy[cut + 1])
        for i in range(n):
            (flr if y[i] < thr else act).append(i)
    else:
        act = list(range(n))
    at = [t[i] for i in act]
    if len(act) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    # ---- de-glitch active (in time order) ----
    ay = [y[i] for i in act]
    m = len(ay)
    gl = [False] * m
    for i in range(m):
        nb = [ay[j] for j in range(max(0, i - 3), min(m, i + 4)) if j != i]
        md = med(nb)
        sg = 1.4826 * med([abs(z - md) for z in nb])
        if sg < 0.04:
            sg = 0.04
        if abs(ay[i] - md) > max(0.45, 5 * sg):
            gl[i] = True
    ct = [at[i] for i in range(m) if not gl[i]]
    cy = [ay[i] for i in range(m) if not gl[i]]
    cn = len(ct)
    if cn < 15:
        return "insufficient_data", None
    # ---- scan on thinned series, time windows ----
    stp = max(1, (cn + 599) // 600)
    tt2 = ct[::stp]
    yy2 = cy[::stp]
    n2 = len(tt2)
    cands = []
    for s in range(n2):
        S = tt2[s]
        a = bisect_left(tt2, S - 15)
        pre = yy2[a:s]
        if len(pre) < 6 or (s - a >= 1 and tt2[s - 1] - tt2[a] < 10):
            a = bisect_left(tt2, S - 30)
            pre = yy2[a:s]
        if len(pre) < 6 or (s - a >= 1 and tt2[s - 1] - tt2[a] < 10):
            a = max(0, s - 150)
            pre = yy2[a:s]
        b = bisect_right(tt2, S + 16)
        post = yy2[s:b]
        if len(post) < 7 or (b - s >= 1 and tt2[b - 1] - tt2[s] < 14):
            b = bisect_right(tt2, S + 32)
            post = yy2[s:b]
        if len(post) < 7 or (b - s >= 1 and tt2[b - 1] - tt2[s] < 14):
            b = min(n2, s + 150)
            post = yy2[s:b]
        if len(pre) < 6 or len(post) < 7:
            continue
        if tt2[s - 1] - tt2[a] < 10 or tt2[b - 1] - tt2[s] < 14:
            continue
        dmed = med(post) - med(pre)
        pk = None
        for j in range(s, min(b, s + 25) - 2):
            r = med(yy2[j:j + 3])
            if pk is None or r > pk:
                pk = r
        dpeak = (pk - med(pre)) if pk is not None else -9
        if dmed >= 0.18 or dpeak >= 0.25:
            cands.append((S, dmed, dpeak))
    if not cands:
        return rule_c(t, y, act, flr, ct, cy)
    ft = [t[i] for i in flr]
    # pick the earliest STRONG median elevation: the earliest candidate
    # at a fixed absolute level can be baseline wander (an accelerating
    # rise sits on a drifting baseline). Take the earliest candidate
    # whose median difference reaches 70% of the maximum: strong enough
    # to skip wander, early enough that the onset search reaches back
    # to the true start. The peak tier backs it up for small changes.
    mx = max(c[1] for c in cands)
    if mx >= 0.18:
        pick = min(c[0] for c in cands if c[1] >= 0.7 * mx)
    else:
        pick = min(c[0] for c in cands if c[2] >= 0.25)
    pick_c = min((c for c in cands if c[0] == pick),
                 key=lambda c: -max(c[1], c[2]))
    rest = []
    for c in sorted(cands, key=lambda c: c[0]):
        if abs(c[0] - pick) <= 3:
            continue
        if all(abs(c[0] - r[0]) > 3 for r in rest):
            rest.append(c)
    order = [pick_c] + rest[:9]
    # Triple first, then grid. The grid's two-line break is a useful
    # fallback for ramps, but alone it lands on baseline wander.
    # Triple fires on a sustained departure and is the primary onset
    # finder; the grid only runs when triple finds nothing.
    for S, dmed, dpeak in order:
        on = triple(ct, cy, S)
        if on is None:
            continue
        r = classify(ct, cy, on, ft, at)
        if r is not None:
            return refine(ct, cy, r, ft, at)
    for S, dmed, dpeak in order:
        g = grid(ct, cy, S)
        on = g[0] if g is not None else S
        r = classify(ct, cy, on, ft, at)
        if r is not None:
            return refine(ct, cy, r, ft, at)
    return rule_c(t, y, act, flr, ct, cy)


def classify(ct, cy, onset, ft, at, prompt=True):
    cn = len(ct)
    pre_idx = [i for i in range(cn) if ct[i] < onset]
    post_idx = [i for i in range(cn) if ct[i] >= onset]
    if len(pre_idx) < 6 or len(post_idx) < 7:
        return None
    if ct[pre_idx[-1]] - ct[pre_idx[0]] < 10:
        return None
    if ct[post_idx[-1]] - ct[post_idx[0]] < 14:
        return None
    # baseline over a long pre window (averages out daily/weekly
    # cycles) and the pre-onset upper level (recurring operating levels
    # must not look like a new plateau)
    P = med([cy[i] for i in pre_idx[-30:]])
    pre40 = sorted([cy[i] for i in pre_idx[-40:]])
    hi = pre40[(9 * len(pre40)) // 10] if pre40 else P
    post = [(ct[i], cy[i]) for i in post_idx]
    e_vals = [yy for tt, yy in post if tt < onset + 21]
    if len(e_vals) < 4:
        e_vals = [yy for _, yy in post[:10]]
    E = med(e_vals)
    # promptness: the elevation must actually begin near the onset. If
    # the first 7 days after the onset sit at baseline, the elevation
    # only shows up after a long inactive gap (a restart transient),
    # not a change at this onset. Skipped for refined onsets
    # (prompt=False), where the elevation-follows check in refine
    # already guards this path.
    post7 = [yy for tt, yy in post if tt < onset + 7]
    if prompt and len(post7) >= 2 and med(post7) <= P + 0.05:
        return None
    L = med([yy for _, yy in post[-10:]])
    pk = None
    for j in range(len(post) - 2):
        r = med([post[j][1], post[j + 1][1], post[j + 2][1]])
        if pk is None or r > pk:
            pk = r
    if pk is None:
        return None
    d_end = L - P
    d_peak = pk - P
    d_early = E - P
    if d_peak < 0.18:
        return None
    k = len(post)
    first = med([yy for _, yy in post[:max(1, k // 3)]]) if k >= 6 else E
    mid = med([yy for _, yy in post[k // 3:2 * k // 3]]) if k >= 6 else E
    late = med([yy for _, yy in post[2 * k // 3:]]) if k >= 6 else L
    thr_e = P + 0.5 * d_peak
    # sustained: the elevation must be one contiguous episode, not
    # recurring crests. Collect the runs of consecutive post readings
    # above the threshold (allowing a single dip); a cycle's crests
    # give runs of 1-3, a real spike holds for days.
    runs = []
    cur = 0
    cur_t0 = None
    cur_t1 = None
    gp = 0
    for tt, yy in post:
        if yy > thr_e:
            if cur == 0:
                cur_t0 = tt
            cur += 1
            cur_t1 = tt
            gp = 0
        else:
            if gp == 0 and cur > 0:
                gp = 1
                continue
            if cur > 0:
                runs.append((cur_t0, cur_t1, cur))
            cur = 0
            cur_t0 = None
            gp = 0
    if cur > 0:
        runs.append((cur_t0, cur_t1, cur))
    best_run = 0
    best_span = 0.0
    for t0, t1, ln in runs:
        if ln > best_run:
            best_run = ln
            best_span = t1 - t0
    sustained = best_run >= 4 and best_span >= 2
    # recurring: a second distinct elevation episode well after the
    # first, separated by a real return toward baseline. A slow
    # recovery's tail can hover near the threshold and re-cross it at
    # the very end — that is one episode, not a cycle, so the return
    # must dip well back: the 25th percentile of the readings between
    # the episodes must fall below P + 0.25*d_peak.
    big = [r for r in runs if r[2] >= 2]
    recurring = False
    for j in range(len(big) - 1):
        t0a, t1a, _ = big[j]
        t0b, _, _ = big[j + 1]
        if t0b - t0a < 7:
            continue
        valley = sorted(yy for tt, yy in post if t1a < tt < t0b)
        if valley and valley[len(valley) // 4] < P + 0.25 * d_peak:
            recurring = True
            break
    pv = [x for x in at if x < onset]
    gap = onset - pv[-1] if pv else 0
    trans = gap > 4 and any(pv[-1] < x < onset for x in ft)
    recur = sum(1 for tt, yy in zip(ct, cy)
                if tt < onset and yy > P + 0.5 * d_peak)
    rf = (d_peak - d_end) / d_peak if d_peak > 0 else 0
    # spike: elevation + recovery, not a restart transient, not recurring
    if sustained and not trans and recur < 2 and not recurring and pk > hi + 0.05:
        if d_end < 0.12 and d_peak >= 0.25:
            return ("spike_recovery", onset)
        if rf > 0.5:
            return ("spike_recovery", onset)
    # mid-window elevation: the change must persist into the 2nd-3rd
    # week after the onset. A noise excursion that merely precedes a
    # much later real rise leaves this window at baseline. Skipped
    # when the window has too few readings (a gap right after onset).
    midw = [yy for tt, yy in post if onset + 7 <= tt <= onset + 21]
    mid_ok = len(midw) < 3 or med(midw) > P + 0.15
    # step / rise: the end level must clear the pre-onset upper level.
    # A rise keeps climbing through the end: the level well after the
    # transition (onset+10..20) must still sit clearly below the end
    # level. A step's plateau is already reached by then.
    e12 = [yy for tt, yy in post if onset + 10 <= tt <= onset + 20]
    E12 = med(e12) if len(e12) >= 3 else first
    if d_early > 0.12 and d_end > 0.18 and L > hi + 0.05 and mid_ok:
        if L - E12 > 0.15:
            return ("sustained_rise", onset)
        return ("step_stable", onset)
    if d_early > 0.12 and d_end >= 0.12 and L > hi + 0.05:
        if late - mid < -0.05 and not recurring:
            return ("spike_recovery", onset)
        if not mid_ok:
            return None
        if L - E12 > 0.15:
            return ("sustained_rise", onset)
        return ("step_stable", onset)
    return None


def rule_c(t, y, act, flr, ct, cy):
    cn = len(ct)
    if cn < 15:
        return "insufficient_data", None
    at = [t[i] for i in act]
    t_last = at[-1]
    # the pre-tail reference is the last active reading before the
    # earliest possible tail (the last 5 readings), shared by all k:
    # for a shorter tail the previous tail reading itself must not
    # count as the "pre" activity, or a floor gap before the episode
    # is hidden and the time/floor checks never fire.
    pre_tail = [x for x in at if x < ct[cn - 5]]
    t_pre = pre_tail[-1] if pre_tail else ct[cn - 5]
    for k in (5, 4, 3, 2):
        tail = cy[cn - k:]
        base = med(cy[:cn - k])
        if med(tail) - base <= 0.25:
            continue
        if sum(1 for z in tail if z > base + 0.18) < k - 1:
            continue
        t_first = ct[cn - k]
        if t_last - 0.5 * (t_pre + t_first) >= 7:
            continue
        if t_pre < t_first - 4 and any(t_pre < t[i] < t_first for i in flr):
            continue
        tm = med(tail)
        bad = False
        for j in range(0, cn - k - 3):
            if abs(med(cy[j:j + 5]) - tm) < 0.12:
                bad = True
                break
        if bad:
            continue
        return "insufficient_data", None
    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for fn in sorted(os.listdir(inp)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(inp, fn), encoding="utf-8") as f:
            d = json.loads(f.readline())
        lab, on = solve(d["timestamps"], d["values"])
        res = {"label": lab, "onset_time": on}
        with open(os.path.join(outp, fn[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
