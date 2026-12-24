![kerneltune](docs/banner.gif)

# kerneltune

Finds the fastest kernel layout for one matrix multiplication on your GPU, by timing the sensible ones, and makes vLLM use it.

[Humming](https://github.com/vllm-project/humming) compiles the kernels that quantized language models spend most of their time in. It picks tile sizes and pipeline settings from rules per GPU generation, not by measuring your card. On our cards those rules left 8 to 20 percent on the table:

| Card | Rows | Humming's default | Tuned | Time saved |
|---|---|---|---|---|
| RTX 3080 | 64 | 319 us | 257 us | 20% |
| RTX 3080 | 128 | 510 us | 471 us | 8% |
| RTX 3070 | 64 | 469 us | 375 us | 20% |
| RTX 3070 | 128 | 756 us | 684 us | 9% |

One layer of 39,936 by 6,656, 4-bit weights and 8-bit inputs in groups of 128, random weights, Humming 0.1.21.post1. Rows are chats decoding at once, or tokens in a prefill step. This is time per matrix step, not tokens per second of a whole model. We have measured these two cards with this version of the tool and nothing else.

## Use

Needs an NVIDIA GPU with nothing else running on it.

Ubuntu and Debian refuse `pip install` outside a virtual environment. There, first run `sudo apt install git python3-venv && python3 -m venv .venv && . .venv/bin/activate`.

```
pip install "kerneltune[gpu] @ git+https://github.com/decentralizeallengineering/kerneltune"
kerneltune --shape 39936,6656 --rows 64,128
```

`--shape` is outputs,inputs of the layer as the server runs it: vLLM joins some layers, for example the two of a gated feed-forward block, so count both. Two row counts took a little over three minutes. The result goes to `layouts.json`; tune another shape or card into the same file.

Then start vLLM as always, with one setting. It loads kerneltune as a plugin in every worker; no file of vLLM or Humming is changed:

```
KERNELTUNE_LAYOUTS=layouts.json vllm serve ...
```

A line in the log says when measured layouts are in use. In your own code: `from kerneltune.apply import use; use("layouts.json")` before the first call.

## How it decides

1. Tile sizes first: 375 candidates for 64 rows, 486 for 128, and 66 to 972 for the other row counts up to 2,048. For a few of those, such as 161 to 176, no shape fits and the default stays. Then buffering and pipeline depth of the best five, then load order and loop unrolling of the best four.
2. Each round looks at all candidates three times and at the best quarter seven times. The candidates take turns, so a card that warms up slows all of them alike.
3. Before every timed call the cache is flushed, because in a model the weights come from memory.
4. A layout counts only if its output matches the default's to within 0.5 percent, which is 16-bit rounding.
5. The last eight and the default run 25 times each. A layout wins only if it beats the default by more than 2 percent and by more than the spread of the measurements. Otherwise the default stays.

A layout is used only for the same kind of layer on the same model of card, and only for row counts that need as many tiles as the one it was timed at. Everything else keeps Humming's own choice.

## Limits

- Dense layers only, not mixture of experts.
- Tuned for the version of Humming you measured with. Measure again after an update.
- The tile list was made on RTX 30 and 40 cards. Newer generations have kernel types it does not try; there the default may well win.
- `examples/` holds our two results, for reading. Use your own.

## Neighbours

[llm-rig](https://github.com/decentralizeallengineering/llm-rig) shares and guards the GPUs of a home lab. kerneltune makes one kernel on one of them faster.
