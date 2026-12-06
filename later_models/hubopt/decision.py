"""Open "System One" decision models (pointer head over options) scored locally on CPU.

Port of decision-levers/reproduce/experiments/clones/score_pointer.py (Benjy's own vetted code). No downloaded
code is executed: the inference path re-implements the official serving path of
  Kev     github.com/jaredpalmer/kev @ 2074cc44 (encode with option_isolation=False, PointerHead, LoRA merge)
  OpenJev github.com/alanhuangyoo/OpenJev @ da6a68fb (same delimiters and encode; merged Qwen3 backbone + head)
Weights load through transformers with trust_remote_code=False; head.pt with weights_only=True.

One request = one choice question over K options:
  <|fim_prefix|> state <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>
logits_k = k(h[</opt>_k]) . q(h[<decide>]) / sqrt(d). Raw logits are returned; softmax(z / T) gives the
model's calibrated probabilities. Option order is shuffled per query (seeded) and undone before returning, so
position effects average out instead of masquerading as hubs (Arm B design in the proposal).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

SPECIAL = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
HF = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
MODELS = {
    "kev-0.8b": {"repo": "jaredpalmer/kev-0.8b", "rev": "bf75a6a8848ea6960ff2ed108d9ed44c2941174f", "kind": "kev"},
    "openjev-1.7b": {"repo": "alanhuangya/OpenJev-1.7B", "rev": "7418ae8b6e3b6a6507a8a58729ae491cd1c732d9", "kind": "openjev"},
    # GPU only (Colab T4); revision resolved and recorded at first download
    "kev-4b": {"repo": "jaredpalmer/kev-4b", "rev": None, "kind": "kev"},
    # GPU only (Modal H100). LoRA on Qwen3.5-9B-Base, Apache-2.0, card checked 2026-12-04: its main branch is Kev v2
    # (Kev-0.8B/4B here are v1.0), so the version differs as well as the size. Revision recorded at first download.
    "kev-9b": {"repo": "jaredpalmer/kev-9b", "rev": None, "kind": "kev"},
}
INSTRUCTIONS = "Which intent does this user request express?"


def snap(repo: str, rev: str | None) -> Path:
    """Local snapshot if cached, else download (Colab). Weights and configs only; no code is run."""
    if rev:
        p = HF / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        if p.exists():
            return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=rev))


def _user_tokens(tok, text: str) -> list[int]:
    return tok(_SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids


def _fp32up(torch, model, lora=None, scale=1.0):
    """Linear/Embedding weights stay in stored bf16 and are upcast per call; all else fp32 (fp32 numbers, half the RAM)."""
    import torch.nn.functional as F
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ab = (lora or {}).get(name)

            def fwd(x, mod=mod, ab=ab):
                y = F.linear(x, mod.weight.float(), None if mod.bias is None else mod.bias.float())
                return y + scale * F.linear(F.linear(x, ab[0]), ab[1]) if ab is not None else y
            mod.forward = fwd
        elif isinstance(mod, torch.nn.Embedding):
            mod.forward = (lambda ids, mod=mod: F.embedding(ids, mod.weight, mod.padding_idx).float())
        else:
            for _, p in mod.named_parameters(recurse=False):
                p.data = p.data.float()
            for bn, buf in list(mod.named_buffers(recurse=False)):
                if buf.is_floating_point():
                    setattr(mod, bn, buf.float())


class PointerModel:
    def __init__(self, key: str, threads: int = 8, device: str = "cpu"):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch, self.key = torch, key
        spec = MODELS[key]
        run = snap(spec["repo"], spec["rev"])
        if spec["kind"] == "kev":
            meta = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
            base = snap(meta["base"], meta["base_revision"])
            self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
            lm = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="eager",
                                                      trust_remote_code=False).model.to(device)
            acfg = json.loads((run / "adapter_config.json").read_text())
            lora = {}
            for k, v in load_file(run / "adapter_model.safetensors").items():
                m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", k)
                lora.setdefault(m.group(1), [None, None])["AB".index(m.group(2))] = v.float().to(device)
            _fp32up(torch, lm, {k: tuple(v) for k, v in lora.items()}, acfg["lora_alpha"] / acfg["r"])
            head_sd, self.T, dp = meta["head"], float(meta["temperature"]), int(meta["head_dim"])
            self.max_state = 65536
        else:
            wj = json.loads((run / "wev.json").read_text())
            self.tok = AutoTokenizer.from_pretrained(run, trust_remote_code=False)
            lm = AutoModel.from_pretrained(run, dtype=torch.bfloat16, attn_implementation="eager",
                                           trust_remote_code=False).to(device)
            _fp32up(torch, lm)
            head_sd = {k.removeprefix("head."): v for k, v in load_file(run / "head.safetensors").items()}
            self.T, dp = float(wj.get("temperature", 1.0)), int(wj["head_dim"])
            self.max_state = int(wj.get("max_state", 4096))
        self.head = torch.nn.ModuleDict({"q": torch.nn.Linear(lm.config.hidden_size, dp),
                                         "k": torch.nn.Linear(lm.config.hidden_size, dp)})
        self.head.load_state_dict({k: v.float() for k, v in head_sd.items()}, strict=True)
        self.device = device
        self.lm, self.dp = lm.eval(), dp    # already on device; fp32up closures hold device tensors
        self.head = self.head.to(device).eval()
        self.revision = run.name
        self.ids = [self.tok.convert_tokens_to_ids(t) for t in SPECIAL]
        self._opt_cache: dict[str, list[int]] = {}

    def _opt(self, text: str) -> list[int]:
        if text not in self._opt_cache:
            self._opt_cache[text] = _user_tokens(self.tok, text)
        return self._opt_cache[text]

    def logits(self, state: str, options: list[str], instructions: str = INSTRUCTIONS) -> np.ndarray:
        torch = self.torch
        s_id, q_id, o_id, c_id, d_id = self.ids
        ids = [s_id] + _user_tokens(self.tok, state)[: self.max_state - 1]
        ids += [q_id] + _user_tokens(self.tok, instructions)
        ends = []
        for o in options:
            ids += [o_id] + self._opt(o) + [c_id]
            ends.append(len(ids) - 1)
        ids.append(d_id)
        with torch.inference_mode():
            dev = self.device
            hs = self.lm(input_ids=torch.tensor([ids], device=dev), position_ids=torch.arange(len(ids), device=dev)[None],
                         use_cache=False).last_hidden_state[0].float()
            z = (self.head["k"](hs[torch.tensor(ends, device=dev)]) @ self.head["q"](hs[len(ids) - 1])) / (self.dp ** 0.5)
        return z.float().cpu().numpy().astype(np.float64)

    def score_shuffled(self, state: str, options: list[str], seed: int) -> np.ndarray:
        """Logits in canonical option order, computed with a seeded per-query shuffle of the shown order."""
        perm = np.random.default_rng(seed).permutation(len(options))
        z = self.logits(state, [options[i] for i in perm])
        out = np.empty(len(options))
        out[perm] = z
        return out
