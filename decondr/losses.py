import torch
from torch.nn import functional as F

_TRIPLES = list(zip(*[(i, j, k) for i in range(5) for j in range(5) for k in range(5) if abs(i - j) < abs(i - k)]))
_IDX_I = torch.tensor(_TRIPLES[0], dtype=torch.long)
_IDX_J = torch.tensor(_TRIPLES[1], dtype=torch.long)
_IDX_K = torch.tensor(_TRIPLES[2], dtype=torch.long)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum(1) / mask.sum(1).clamp_min(1.0)


def _moments(z: torch.Tensor, mask: torch.Tensor):
    n = mask.sum(1)[:, None, None]
    mu = (z * mask[:, :, None]).sum(1, keepdim=True) / n.clamp_min(1.0)
    centered = (z - mu) * mask[:, :, None]
    cov = torch.bmm(centered.transpose(1, 2), centered) / (n - 1.0).clamp_min(1.0)
    return mu, cov


def coral_loss(z_src: torch.Tensor, z_tgt: torch.Tensor, mask_src: torch.Tensor) -> torch.Tensor:
    ms, cs = _moments(z_src, mask_src)
    mt, ct = _moments(z_tgt, torch.ones_like(z_tgt[:, :, 0]))
    return ((ms - mt).square().sum((1, 2)) + (cs - ct).square().sum((1, 2))) / (4.0 * z_src.shape[-1])


def joint_ordinal_loss(
    logits: torch.Tensor,
    z_norm: torch.Tensor,
    proto_norm: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    dev = logits.device
    ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")

    probs = logits.softmax(-1)
    cum_ge = torch.stack([probs[:, :, k:].sum(-1) for k in range(1, 5)], dim=-1).clamp(1e-6, 1.0 - 1e-6)
    pos_w = torch.tensor([1.2, 1.5, 2.5, 3.0], device=dev)[None, None, :]
    truth = (targets.unsqueeze(-1) >= torch.arange(1, 5, device=dev)).float()
    bce = -(pos_w * truth * cum_ge.log() + (1.0 - truth) * (1.0 - cum_ge).log()).mean(-1)

    grades = torch.arange(5, device=dev, dtype=logits.dtype)
    exp_grade = (probs * grades).sum(-1)
    margin = torch.where(targets >= 3, 2.5, 1.0) * F.relu(targets.float() - exp_grade)

    py = proto_norm.gather(1, targets.unsqueeze(-1).expand(-1, -1, proto_norm.size(2)))
    pull = 1.0 - (z_norm * py).sum(-1)

    sim = torch.bmm(proto_norm, proto_norm.transpose(1, 2))
    ordinal = F.relu(sim[:, _IDX_I.to(dev), _IDX_K.to(dev)] - sim[:, _IDX_I.to(dev), _IDX_J.to(dev)] + 0.15).mean(1)

    return masked_mean(0.6 * ce + 0.6 * bce + 0.3 * margin + 0.15 * pull, mask) + 0.075 * ordinal
