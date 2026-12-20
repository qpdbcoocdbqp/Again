"""Weight-only int8 Linear: weights stay resident as int8 + per-output-channel scale and are only cast to the compute dtype inside forward."""

import torch
import torch.nn.functional as F
from safetensors import safe_open


class Int8Linear(torch.nn.Module):
    """y = x @ (q * scale)^T + bias, with q int8 [out, in]."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.register_buffer("qweight", qweight.contiguous())  # int8
        self.register_buffer("scale", scale.float().contiguous())  # [out]
        self.bias = None if bias is None else torch.nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.out_features, self.in_features = qweight.shape

    @property
    def weight(self) -> torch.Tensor:  # some code reads .weight directly: dequantize temporarily, never kept resident
        return self.qweight.float() * self.scale[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        x = x.to(dt)
        # Fold scale into the weight before the matmul: computing x@q first and multiplying by scale afterwards makes the
        # intermediate 1/scale times larger than the true value, which overflows to inf -> NaN under fp16 (the tokenizer decoder runs in fp16 autocast).
        w = self.qweight.to(dt) * self.scale.to(dt)[:, None]
        y = F.linear(x, w)
        return y if self.bias is None else y + self.bias.to(dt)


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = w.float()
    scale = (w.abs().amax(dim=1).clamp(min=1e-8) / 127.0).float()
    return (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale


def quantize_remaining_linears(model: torch.nn.Module, min_numel: int = 65536) -> tuple[int, float]:
    """Quantize in place any nn.Linear still in the model (e.g. Meta DINOv2, which is not in the int8 file). Returns (layer count, GiB saved)."""
    n, saved = 0, 0
    for _name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear) and child.weight.numel() >= min_numel:
                q, scale = _quantize(child.weight.data)
                saved += child.weight.numel() * (child.weight.element_size() - 1)
                setattr(mod, cname, Int8Linear(q, scale, child.bias))
                n += 1
    return n, saved / 2**30


def load_int8_weights(model: torch.nn.Module, path: str, external_prefixes: tuple[str, ...] = ()) -> dict:
    """Load an int8 safetensors file into the model (unused keys are skipped without being read into memory).

    - `X.qweight` + `X.scale`: if the module owning X is an nn.Linear it becomes an Int8Linear, otherwise (conv etc.) it is dequantized to the parameter dtype.
    - Every other tensor (norm / bias / buffer ...) is copied into the matching parameter.
    Every model parameter must be covered, or fall under `external_prefixes` (parts whose weights are loaded separately, e.g. DINOv2); otherwise an error is raised so
    randomly initialized weights never silently take part in the computation.
    """
    modules = dict(model.named_modules())
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    covered: set[str] = set()
    stats = {"linear": 0, "other": 0, "plain": 0, "skipped": 0}
    with safe_open(path, framework="pt") as f:
        keys = list(f.keys())
        keyset = set(keys)
        # A quantization scale is a "<name>.scale" that has a matching .qweight next to it. Note RMSNorm parameters are themselves called "scale", so they must not all be skipped
        quant_scale = {k for k in keys if k.endswith(".scale") and k[: -len(".scale")] + ".qweight" in keyset}
        # Copy unquantized tensors first (including Linear biases) so Int8Linear picks up the loaded bias afterwards
        for k in keys:
            if k.endswith(".qweight") or k in quant_scale:
                continue
            t = tensors.get(k)
            if t is None:
                stats["skipped"] += 1
                continue
            v = f.get_tensor(k)
            assert v.shape == t.shape, f"{k}: {tuple(v.shape)} != {tuple(t.shape)}"
            t.data.copy_(v.to(t.dtype))
            covered.add(k)
            stats["plain"] += 1
        for k in keys:
            if not k.endswith(".qweight"):
                continue
            name = k[: -len(".qweight")]
            mod_name, _, leaf = name.rpartition(".")
            mod = modules.get(mod_name)
            if mod is None or name not in tensors and not isinstance(mod, torch.nn.Linear):
                stats["skipped"] += 1
                continue
            q, scale = f.get_tensor(k), f.get_tensor(name + ".scale")
            if isinstance(mod, torch.nn.Linear) and leaf == "weight":
                parent_name, _, child = mod_name.rpartition(".")
                setattr(modules[parent_name] if parent_name else model, child, Int8Linear(q, scale, mod.bias))
                stats["linear"] += 1
            else:
                p = tensors[name]
                p.data.copy_((q.float().reshape(q.shape[0], -1) * scale[:, None]).reshape(q.shape).to(p.dtype))
                stats["other"] += 1
            covered.add(name)
    missing = [n for n in tensors if n not in covered and not n.startswith(external_prefixes)]
    if missing:
        raise RuntimeError(f"int8 file does not cover {len(missing)} model tensors, e.g.: {missing[:5]}")
    return stats
