"""The search and the hand-over, on a pretend card whose fastest layout is known."""
import json
import random

from kerneltune.apply import wrap
from kerneltune.search import key, ranges, tiles, tune

BEST = {"block_shape": [64, 128, 128], "num_stages": 3, "num_ctas_per_sm": 2, "evict_weights_first": True, "raster_group_m": 4}


def card(default=200.0, noise=0.01, slower=()):
    dice, asked = random.Random(1), []

    def measure(layouts, times):
        def cost(c):
            return default if c is None else 100 + 12 * sum(c.get(k) != v for k, v in BEST.items()) + 5 * abs(c["warp_shape"][1] - 32) / 16
        asked.extend(layouts)
        return [[cost(c) * dice.gauss(1, noise) for _ in range(times)] for c in layouts]
    return measure, asked


def test_finds_the_known_best():
    measure, asked = card()
    got = tune(64, lambda c: c, measure)
    assert all(got["layout"][k] == v for k, v in BEST.items()) and got["us"] < 104 and round(got["default_us"]) in range(196, 205)


def test_keeps_the_default_when_the_gain_is_noise():
    assert tune(64, lambda c: c, card(default=99.5)[0])["layout"] is None
    assert tune(64, lambda c: c, card(default=112, noise=0.2)[0])["layout"] is None


def test_never_times_a_layout_that_is_not_usable():
    measure, asked = card()
    tune(64, lambda layouts: [c for c in layouts if c["num_stages"] != 3], measure)
    assert all(c is None or c["num_stages"] != 3 for c in asked)


def test_stops_when_time_is_up():
    left = iter([True, False])
    measure, asked = card()
    assert tune(64, lambda c: c, measure, lambda: next(left))["layout"] and not any(c and "raster_group_m" in c for c in asked)


def test_tiles_waste_little_and_repeat_nothing():
    for rows in (16, 48, 64, 100, 256, 768):
        got = list(tiles(rows))
        assert got and len({key(t) for t in got}) == len(got)
        assert all(-(-rows // t["block_shape"][0]) * t["block_shape"][0] <= 1.05 * -(-rows // 16) * 16 for t in got)


def test_ranges_cover_every_row_count_once_and_only_where_measured():
    a, b = {"block_shape": [32, 128, 64]}, {"block_shape": [64, 128, 64]}
    got = ranges([{"rows": 128, "layout": b}, {"rows": 32, "layout": a}, {"rows": 256, "layout": None}], [[0, 48, "own1"], [48, 1 << 30, "own2"]])
    assert got == [[0, 32, a], [32, 48, "own1"], [48, 64, "own2"], [64, 128, b], [128, 1 << 30, "own2"]]


def test_measured_layouts_are_used_for_that_layer_on_that_card_only():
    layer, asked = {"shape_n": 8, "shape_k": 4, "sublayer_name": ""}, []
    own = lambda *a, **k: asked.append(a) or "own"
    file = [{"for": ["Card A", {"shape_n": 8, "shape_k": 4}], "ranges": [[0, 9, "ours"]]}]
    assert wrap(own, file, lambda d: "Card A")(json.loads(json.dumps(layer)), device=0) == [[0, 9, "ours"]]
    assert wrap(own, file, lambda d: "Card B")(layer, device=0) == "own"
    assert wrap(own, file, lambda d: "Card A")({**layer, "shape_n": 16}, device=0) == "own"
    assert wrap(own, file, lambda d: "Card A")(layer, device=0, use_batch_invariant=True) == "own"
