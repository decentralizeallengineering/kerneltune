"""Which layouts to try, and how to pick one without believing noise. No GPU in this file."""
import itertools
import statistics

STAGES, PER_SM = (2, 3, 4), (1, 2, 3)


def tiles(rows):
    """Block and warp shapes that waste at most 5% of the rows and keep 2 to 16 warps busy."""
    least = -(-rows // 16) * 16
    for m in (16, 32, 48, 64, 80, 96, 112, 128, 192, 256):
        if -(-rows // m) * m > 1.05 * least or m < min(rows / 4, 64):
            continue
        for warp_m in {m, m // 2, m // 4}:
            if warp_m < 16 or warp_m % 16:
                continue
            for (n, warp_n), (k, warp_k) in itertools.product(((64, 16), (64, 32), (64, 64), (128, 16), (128, 32), (128, 64), (256, 32), (256, 64)), ((64, 64), (128, 64), (128, 128))):
                if 2 <= (m // warp_m) * (n // warp_n) * (k // warp_k) <= 16:
                    yield {"block_shape": [m, n, k], "warp_shape": [warp_m, warp_n, warp_k]}


def rounds(rows):
    """Three rounds. Each takes the best of the round before and varies what that round left alone."""
    yield 5, lambda best: [{**t, "num_stages": s, "num_ctas_per_sm": c, "use_stream_k": True} for t in tiles(rows) for s, c in ((3, 1), (2, 2), (2, 1))]
    yield 4, lambda best: [{**t, "num_stages": s, "num_ctas_per_sm": c, "smem_reuse_mode": r, "output_chunk_rows": o, "evict_weights_first": True}
                           for t in best for s in STAGES for c in PER_SM for r in ("none", "last_stage", "all_stages") for o in (0, 32, 64)]
    yield 4, lambda best: [{**t, "raster_group_m": g, "evict_weights_first": e, "use_stream_k": k, "consumer_stage_unroll": u}
                           for t in best for g in (1, 2, 4, 8) for e in (False, True) for k in (True, False) for u in (1, t["num_stages"])]


def key(layout):
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in layout.items()))


def tune(rows, usable, measure, more_time=lambda: True, gain=0.02, say=lambda text: None):
    """usable(layouts) keeps those that compile, fit and give the right output. measure(layouts, times) returns a list of samples for each,
    taken in turn so that a card that warms up slows all of them alike. None stands for the library's own choice.

    Returns {default_us, us, layout}; layout is None when nothing beat the default by more than the gain and by more than the noise."""
    seen, ranked = set(), []
    for keep, make in rounds(rows):
        if not more_time():
            say(f"rows {rows}: time is up, later rounds skipped")
            break
        fresh = [c for c in make([c for _, c in ranked[:keep]]) if key(c) not in seen]
        seen |= {key(c) for c in fresh}
        good = usable(fresh)
        for share, times in ((1, 3), (0.25, 7)):  # a quick look at all, a closer look at the best quarter
            good = good[:max(12, int(len(good) * share))]
            timed = sorted(zip(map(statistics.median, measure(good, times)), good), key=lambda pair: pair[0])
            good = [c for _, c in timed]
        ranked = sorted(ranked + timed, key=lambda pair: pair[0])
        say(f"rows {rows}: {len(fresh)} layouts tried, best so far {ranked[0][0]:.0f} us" if ranked else f"rows {rows}: no usable layout")
    finals = [None] + [c for _, c in ranked[:8]]
    samples = measure(finals, 25)
    middle = [statistics.median(s) for s in samples]
    best = min(range(len(finals)), key=middle.__getitem__)
    spread = lambda s: statistics.quantiles(s, n=4)[2] - statistics.quantiles(s, n=4)[0]
    won = best and middle[0] - middle[best] > max(gain * middle[0], spread(samples[0]), spread(samples[best]))
    return {"rows": rows, "default_us": middle[0], "us": middle[best] if won else middle[0], "layout": finals[best] if won else None}


def ranges(found, default):
    """Humming's list form [[above, up to, layout], ...]. A layout serves the row counts that need as many tiles as the one it was timed at.
    Everything else keeps the library's own choice."""
    out, last = [], 0
    own = lambda low, high: [[max(low, a), min(high, b), c] for a, b, c in default if max(low, a) < min(high, b)]
    for one in sorted((f for f in found if f["layout"]), key=lambda f: f["rows"]):
        block = one["layout"]["block_shape"][0]
        low = max(last, (-(-one["rows"] // block) - 1) * block)
        out += own(last, low) + [[low, one["rows"], one["layout"]]]
        last = one["rows"]
    return out + own(last, 1 << 30)
