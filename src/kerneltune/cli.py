"""kerneltune: time every sensible layout of one matrix kernel on this card and keep the fastest.

  kerneltune --shape 26624,6656 --rows 32,64,128
  kerneltune --shape 26624,6656 --rows 64 --input bfloat16

--shape is outputs,inputs of the linear layer. --rows are the row counts to tune for: chats decoding at once, or tokens per prefill step.
Needs a free card: anything else running on it makes the times worthless."""
import argparse
import json
import os
import time


def main(argv=None):
    ask = argparse.ArgumentParser(prog="kerneltune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    numbers = lambda text: [int(v) for v in text.split(",")]
    ask.add_argument("--shape", type=numbers, required=True)
    ask.add_argument("--rows", type=numbers, required=True)
    ask.add_argument("--weight", default="int4")
    ask.add_argument("--group", type=int, default=128, help="weights that share a scale; 0 for one scale per output")
    ask.add_argument("--input", default="int8", help="int8, bfloat16 or float16")
    ask.add_argument("--input-group", type=int, default=128, help="inputs that share a scale; 0 for one scale per row")
    ask.add_argument("--minutes", type=float, default=10, help="for each row count")
    ask.add_argument("--gain", type=float, default=0.02, help="smallest gain worth leaving the default for")
    ask.add_argument("--compilers", type=int, default=min(8, os.cpu_count() or 1))
    ask.add_argument("--out", default="layouts.json")
    a = ask.parse_args(argv)

    from .apply import identity
    from .card import Card
    from .search import ranges, tune
    card, began = Card(*a.shape, a.weight, a.group, a.input, a.input_group, a.compilers), time.time()
    say = lambda text: print(f"{time.time() - began:5.0f} s  {text}", flush=True)
    say(f"{card.name}, {a.weight} weights, {a.input} inputs, {a.shape[0]} by {a.shape[1]}")
    found = []
    for rows in a.rows:
        card.rows(rows)
        end = time.time() + a.minutes * 60
        one = tune(rows, card.usable, card.measure, lambda: time.time() < end, a.gain, say)
        found.append(one)
        say(f"RESULT rows {rows}: default {one['default_us']:.0f} us, " + (f"tuned {one['us']:.0f} us, {1 - one['us'] / one['default_us']:.0%} less: {json.dumps(one['layout'])}" if one["layout"] else "nothing clearly faster, default kept"))
    entry = {"for": json.loads(identity(card.config.to_str(), card.name)), "measured": [{k: f[k] for k in ("rows", "default_us", "us")} for f in found], "ranges": ranges(found, card.default())}
    try:
        with open(a.out, encoding="utf-8") as handle:
            others = [row for row in json.load(handle) if row["for"] != entry["for"]]
    except FileNotFoundError:
        others = []
    with open(a.out, "w", encoding="utf-8") as handle:
        json.dump(others + ([entry] if any(f["layout"] for f in found) else []), handle, indent=1)
    say(f"written to {a.out}")
    return 0
