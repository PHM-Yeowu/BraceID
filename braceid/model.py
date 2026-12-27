import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from braceid import config, frames
from braceid.features import DIMS
from braceid.signatures import N_SIG

NB, N_TYPES = frames.N_BINS, len(frames.TYPES)
PARTS = {"text": 0, "mode": 1, "pair": 2, "member": 3, "out": 4}


class Generator(nn.Module):
    """A pretrained causal LM over [header text | mode tokens | (mode, sensor) pair tokens | member tokens | outputs].
    The numerical tokens enter through linear maps, with learned embeddings of the part of the sequence, the story,
    the bay, the member type and the mode rank. The generator writes one (d, c) bin per member in a fixed order; each
    output step reads the member token and the embedding of the bin drawn before.

    With n_sig signature columns at the end of the member tokens (the adapted generators), a small network of its own
    also turns the signatures and the type of a member into logits of its damage bins, which are added to those of the
    language model (direct path, zero at the start)."""

    def __init__(self, base, tok, n_sig=0):
        super().__init__()
        self.base, self.tok, self.n_sig = base, tok, n_sig
        d = self.d = base.config.hidden_size
        self.std = float(base.get_input_embeddings().weight.detach().float().std())
        self.mem_in, self.pair_in, self.mode_in = (self._linear(n, d) for n in (DIMS[0] + n_sig, *DIMS[1:]))
        self.story, self.bay = nn.Embedding(32, d), nn.Embedding(32, d)
        self.typ, self.rank, self.part = nn.Embedding(N_TYPES, d), nn.Embedding(8, d), nn.Embedding(len(PARTS), d)
        self.prev = nn.Embedding(NB + 1, d)  # index NB is the start token
        for e in (self.story, self.bay, self.typ, self.rank, self.part, self.prev):
            nn.init.normal_(e.weight, std=self.std / 2**0.5)
        self.head = nn.Linear(d, NB)
        if n_sig:
            self.direct = nn.Sequential(nn.Linear(n_sig + N_TYPES, 64), nn.GELU(), nn.Linear(64, frames.N_D))
        for layer in [self.head] + ([self.direct[2]] if n_sig else []):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _linear(self, n, m):
        layer = nn.Linear(n, m)
        nn.init.normal_(layer.weight, std=self.std / n**0.5)
        nn.init.zeros_(layer.bias)
        return layer

    def device(self):
        return self.head.weight.device

    def members(self, f):
        t = lambda a: torch.as_tensor(a, device=self.device())
        return (self.mem_in(t(f["mem"])[:, :DIMS[0] + self.n_sig]) + self.story(t(f["mem_story"]).clamp(max=31))
                + self.bay(t(f["mem_bay"]).clamp(max=31)) + self.typ(t(f["mem_type"])))

    def signature_logits(self, f):
        # (members, bins) of the direct path, the same for all calibration bins
        if not self.n_sig:
            return torch.zeros(len(f["mem"]), NB, device=self.device())
        t = lambda a: torch.as_tensor(a, device=self.device())
        x = torch.cat([t(f["mem"])[:, DIMS[0]:], F.one_hot(t(f["mem_type"]).long(), N_TYPES).float()], 1)
        return self.direct(x).repeat_interleave(frames.N_C, 1)

    def hidden(self, f):
        # the change between the two records taken out of all tokens but the signatures: the current modes, the pairing
        # with them, the shapes and the released signatures
        pairs, modes, mem = (torch.as_tensor(f[k]).clone() for k in ("pairs", "modes", "mem"))
        now = modes[:, 0] == 0
        modes[now, 1:] = 0
        modes[~now, 2:5] = 0
        pairs[:, 5:11] = 0
        mem[:, 22:DIMS[0]] = 0
        return dict(f, pairs=pairs, modes=modes, mem=mem)

    def prefix(self, f):
        # mode and pair ranks beyond the rank table are clamped
        t = lambda a: torch.as_tensor(a, device=self.device())
        ids = t(self.tok(f["header"], add_special_tokens=False)["input_ids"])
        text = self.base.get_input_embeddings()(ids).float() + self.part.weight[PARTS["text"]]
        rank = t(torch.arange(len(f["modes"])).clamp(max=self.rank.num_embeddings - 1))
        modes = self.mode_in(t(f["modes"])) + self.rank(rank) + self.part.weight[PARTS["mode"]]
        pairs = (self.pair_in(t(f["pairs"])) + self.rank(t(f["pair_mode"]).clamp(max=self.rank.num_embeddings - 1))
                 + self.story(t(f["pair_story"]).clamp(max=31)) + self.part.weight[PARTS["pair"]])
        mem = self.members(f)
        return torch.cat([text, modes, pairs, mem + self.part.weight[PARTS["member"]]]), mem

    def run(self, x, mask, pos, past=None):
        out = self.base.model(inputs_embeds=x.to(self.base.dtype), attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=past is not None)
        return out.last_hidden_state.float(), out.past_key_values

    def perturb(self, prev, eps):
        # a share eps of the teacher-forced tokens moves to a neighboring bin in d and in c
        flip = torch.rand(len(prev), device=prev.device) < eps
        flip[0] = False
        i, j = prev // frames.N_C, prev % frames.N_C
        i = (i + torch.randint(-1, 2, i.shape, device=prev.device)).clamp(0, frames.N_D - 1)
        j = (j + torch.randint(-2, 3, j.shape, device=prev.device)).clamp(0, frames.N_C - 1)
        return torch.where(flip, i * frames.N_C + j, prev)

    def logits(self, feats, eps=0.0, hide=0.0):
        # teacher forcing with right padding: logits of every member in the generation order. With the probability hide
        # a problem comes without the change between its records outside the signatures
        seqs, spans, direct = [], [], []
        for f in feats:
            o = torch.as_tensor(f["order"], device=self.device())
            tgt = torch.as_tensor(f["target"][f["order"]], device=self.device())
            prev = torch.cat([torch.tensor([NB], device=self.device()), tgt[:-1]])
            if eps > 0:
                prev = torch.where(prev == NB, prev, self.perturb(prev.clamp(max=NB - 1), eps))
            pre, mem = self.prefix(self.hidden(f) if hide and float(torch.rand(())) < hide else f)
            seqs.append(torch.cat([pre, mem[o] + self.prev(prev) + self.part.weight[PARTS["out"]]]))
            spans.append((len(pre), len(o)))
            direct.append(self.signature_logits(f)[o])
        L, B = max(len(s) for s in seqs), len(seqs)
        x = torch.zeros(B, L, self.d, device=self.device())
        mask = torch.zeros(B, L, dtype=torch.long, device=self.device())
        for b, s in enumerate(seqs):
            x[b, :len(s)] = s
            mask[b, :len(s)] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        h, _ = self.run(x, mask, pos)
        return [self.head(h[b, p:p + n]) + direct[b] for b, (p, n) in enumerate(spans)]

    @torch.no_grad()
    def sample(self, feats, temperature=1.0):
        # left padding, so that all problems write their k-th member at the same step; bins back in member order
        pres = [self.prefix(f) for f in feats]
        B = len(feats)
        Lp = max(len(p) for p, _ in pres)
        n_max = max(len(f["order"]) for f in feats)
        x = torch.zeros(B, Lp, self.d, device=self.device())
        mask = torch.zeros(B, Lp, dtype=torch.long, device=self.device())
        for b, (p, _) in enumerate(pres):
            x[b, Lp - len(p):] = p
            mask[b, Lp - len(p):] = 1
        orders = [torch.as_tensor(f["order"], device=self.device()) for f in feats]
        direct = torch.zeros(B, n_max, NB, device=self.device())
        for b, f in enumerate(feats):
            direct[b, :len(orders[b])] = self.signature_logits(f)[orders[b]]
        prev = torch.full((B,), NB, device=self.device())
        bins = torch.zeros(B, n_max, dtype=torch.long, device=self.device())
        past = DynamicCache()
        for k in range(n_max):
            mem_k = torch.stack([pres[b][1][orders[b][min(k, len(orders[b]) - 1)]] for b in range(B)])
            emb = (mem_k + self.prev(prev) + self.part.weight[PARTS["out"]])[:, None]
            if k == 0:
                emb = torch.cat([x, emb], 1)
            mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=self.device())], 1)
            pos = (mask.cumsum(1) - 1).clamp(min=0)[:, -emb.shape[1]:]
            h, past = self.run(emb, mask, pos, past)
            p = torch.softmax((self.head(h[:, -1]).float() + direct[:, k]) / temperature, -1)
            prev = torch.multinomial(p, 1)[:, 0]
            bins[:, k] = prev
        out = []
        for b, f in enumerate(feats):
            n = len(f["order"])
            inv = torch.empty(n, dtype=torch.long, device=self.device())
            inv[orders[b]] = torch.arange(n, device=self.device())
            out.append(bins[b, :n][inv].cpu().numpy())
        return out


def build(n_sig=0):
    """Qwen2.5-0.5B in bfloat16 with LoRA of rank 64 on all linear layers, and the new layers in float32."""
    tok = AutoTokenizer.from_pretrained(config.MODEL)
    base = AutoModelForCausalLM.from_pretrained(config.MODEL, dtype=torch.bfloat16)
    base = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, target_modules="all-linear", lora_dropout=0.0))
    return Generator(base.base_model.model, tok, n_sig)


def fill(model, path):
    # trained weights; the signature columns that a pretrained generator does not have start at zero
    w = torch.load(path, map_location="cuda", weights_only=True)
    w["mem_in.weight"] = F.pad(w["mem_in.weight"], (0, model.mem_in.in_features - w["mem_in.weight"].shape[1]))
    _, unexpected = model.load_state_dict(w, strict=False)
    assert not unexpected, unexpected[:5]
    return model


def load(path):
    # an adapted generator, or the parent, which has no signatures
    own = "direct.0.weight" in torch.load(path, map_location="cpu", weights_only=True)
    return fill(build(N_SIG if own else 0).cuda(), path).eval()


def trained(model):
    # the weights that training changes: LoRA and the new layers (the base model comes from Hugging Face)
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("base.") or "lora_" in k}


def param_groups(model, lr_lora, lr_other, lr_direct=0.0):
    lora, other, direct = [], [], []
    for n, p in model.named_parameters():
        if n.startswith("direct."):
            direct.append(p)
        elif not n.startswith("base."):
            other.append(p)
        elif "lora_" in n:
            lora.append(p)
        else:
            p.requires_grad_(False)
    groups = [dict(params=lora, lr=lr_lora), dict(params=other, lr=lr_other), dict(params=direct, lr=lr_direct)]
    return [g for g in groups if g["params"]]
