"""Load a Hugging Face causal LM in NF4 4-bit on the GPU, one tensor at a time (2026-10-25/30).

Moved from `scripts/diagnostics/baseline_local_checkers.py` (written for Bespoke-MiniCheck-7B) so
the local small-judge test (`scripts/diagnostics/local_judge.py`) loads its models the same way.

Why not `from_pretrained(quantization_config=...)`: transformers 5.13 memory-maps every
safetensors shard at once (`modeling_utils._load_pretrained_model`), and on this 16 GB-RAM Windows
machine a 7B model's 15 GB of shards exceeds the commit limit ("The paging file is too small",
os error 1455); reading through the map under memory pressure also crashed the process (access
violation). Same result, bounded memory: build the model on the meta device, swap every Linear
except the output head for `bnb.nn.Linear4bit` (NF4, bf16 compute, no double quantisation,
blocksize 64 -- transformers' defaults), then stream each tensor to the GPU with plain file reads,
where `Params4bit.to("cuda")` quantises it.
"""

from __future__ import annotations

from pathlib import Path

# Output heads stay in bf16, as transformers' bitsandbytes integration leaves them.
OUTPUT_HEADS = ("output", "lm_head")


def read_safetensors(path: Path):
    """(name, tensor) pairs read with plain file reads, one tensor in memory at a time. The format
    is an 8-byte little-endian header length, a JSON header of {name: {dtype, shape,
    data_offsets}}, then the raw bytes."""
    import json
    import struct

    import torch
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        base = 8 + n
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            fh.seek(base + start)
            buf = bytearray(fh.read(end - start))
            yield k, torch.frombuffer(buf, dtype=dtypes[meta["dtype"]]).reshape(meta["shape"])


def load_4bit(name: str, trust_remote_code: bool = False):
    """The model `name` (a Hugging Face repo id) in NF4 4-bit on the GPU, in eval mode.

    Handles linears with a bias (Qwen q/k/v) and tied input/output embeddings (Qwen2.5-3B: the
    checkpoint has no separate head, `tie_weights()` points it at the embedding)."""
    import bitsandbytes as bnb
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code,
                                                 dtype=torch.bfloat16)
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if type(child) is torch.nn.Linear and full not in OUTPUT_HEADS:
                setattr(parent, child_name, bnb.nn.Linear4bit(
                    child.in_features, child.out_features, child.bias is not None,
                    compute_dtype=torch.bfloat16, quant_type="nf4", device="meta"))
    modules = dict(model.named_modules())
    root = Path(snapshot_download(name, allow_patterns=["*.safetensors"]))
    for shard in sorted(root.glob("*.safetensors")):
        for k, t in read_safetensors(shard):
            mod_name, _, pname = k.rpartition(".")
            mod = modules[mod_name]
            t = t.to(torch.bfloat16)
            if isinstance(mod, bnb.nn.Linear4bit) and pname == "weight":
                mod.weight = bnb.nn.Params4bit(t, requires_grad=False, quant_type="nf4",
                                               compress_statistics=False, blocksize=64,
                                               module=mod).to("cuda")
            else:
                set_module_tensor_to_device(model, k, "cuda", value=t)
            del t
        print(f"  {shard.name} loaded; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()
    for mod in model.modules():
        for b, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type != "cuda":
                mod._buffers[b] = buf.to("cuda")
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert not missing, f"parameters never loaded: {missing[:5]}"
    return model.eval()
