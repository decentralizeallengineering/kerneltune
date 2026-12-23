"""Use a layouts file. In your own code: kerneltune.apply.use("layouts.json"). In vLLM: set KERNELTUNE_LAYOUTS and start it as always;
vLLM loads this as a plugin in every worker."""
import functools
import json
import logging
import os

log = logging.getLogger("kerneltune")


def identity(config, card):
    """What a layout was measured for: this exact layer kind on this model of card."""
    said = json.loads(config) if isinstance(config, str) else config
    return json.dumps([card, {k: v for k, v in said.items() if k != "sublayer_name"}], sort_keys=True)


def wrap(original, layouts, card_name):
    """Humming asks one function for every layout nobody named. Answer from the file where we measured, and pass on the rest."""
    known, told = {json.dumps(row["for"], sort_keys=True): row["ranges"] for row in layouts}, set()

    @functools.wraps(original)
    def choose(layer_config, shape_m=None, *args, **kwargs):
        plain = shape_m is None and not args and not any(v for k, v in kwargs.items() if k not in ("device", "gemm_type")) and str(getattr(kwargs.get("gemm_type"), "value", kwargs.get("gemm_type") or "dense")) == "dense"
        if plain:
            name = identity(layer_config if isinstance(layer_config, dict) else layer_config.to_str(), card_name(kwargs.get("device")))
            if name in known:
                if name not in told:
                    told.add(name)
                    log.warning("kerneltune: measured layouts in use for one kind of layer")
                return known[name]
        return original(layer_config, shape_m, *args, **kwargs)
    return choose


def use(path):
    import humming.kernel.humming as kernel
    import torch
    with open(path, encoding="utf-8") as handle:
        kernel.get_heuristics_config = wrap(kernel.get_heuristics_config, json.load(handle), torch.cuda.get_device_name)


def vllm_plugin():
    if os.environ.get("KERNELTUNE_LAYOUTS"):
        use(os.environ["KERNELTUNE_LAYOUTS"])
