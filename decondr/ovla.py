import numpy as np
import torch
from torch.nn import functional as F

CLINICAL_PROMPTS_25 = [
    # G0: No DR
    "No obvious fundus abnormality without diabetic retinopathy",
    "Normal color fundus with clear optic disc margin, normal foveal reflex, and no hemorrhage or exudate",
    "No diabetic retinopathy with natural retinal vessel course and no microaneurysms",
    "Healthy flat retina free of exudates, hemorrhages, and neovascularization",
    "Fundus examination showing no apparent retinal microvascular lesions",
    # G1: Mild NPDR
    "Mild NPDR with only a few scattered retinal microaneurysms",
    "Mild DR with sparse punctate posterior-pole microaneurysms and no hemorrhage or exudate",
    "Stage 1 DR showing isolated perifoveal microaneurysms",
    "Mild non-proliferative stage with scattered microaneurysms and no blot hemorrhage or hard exudate",
    "Early DR presenting solely mild capillary microaneurysm changes",
    # G2: Moderate NPDR
    "Moderate NPDR with dot-blot retinal hemorrhages and hard exudates",
    "Moderate DR with multiple posterior-pole microaneurysms, retinal hemorrhages, and yellowish-white hard exudates",
    "Stage 2 DR exhibiting cotton-wool spots, punctate hemorrhages, and macular hard exudates",
    "Moderate non-proliferative stage with prominent intraretinal blot hemorrhages and lipid exudates without neovascularization",
    "Moderate DR featuring scattered hemorrhagic spots, soft cotton-wool spots, and hard exudates",
    # G3: Severe NPDR
    "Severe NPDR with extensive intraretinal hemorrhages across all four quadrants",
    "Severe DR showing venous beading and intraretinal microvascular abnormalities (IRMA)",
    "Stage 3 DR with multi-quadrant flame and blot hemorrhages accompanied by abundant exudates and cotton-wool spots",
    "Severe non-proliferative stage with tortuous beaded retinal veins and prominent IRMA",
    "High-risk severe NPDR with widespread retinal hemorrhages, exudation, and ischemic changes",
    # G4: Proliferative DR
    "Proliferative DR with neovascularization on the optic disc (NVD) or elsewhere (NVE)",
    "Proliferative DR complicated by vitreous hemorrhage or preretinal hemorrhage",
    "Stage 4 DR with epiretinal fibrovascular proliferation membrane and tractional detachment risk",
    "Proliferative stage showing extensive neovascularization, fibrovascular membranes, and panretinal photocoagulation scars",
    "Advanced PDR with optic-disc neovascularization, fibrous proliferative bands, and large preretinal hemorrhage",
]


def build_grade_anchors(concept_embeddings: np.ndarray) -> np.ndarray:
    """Average 25 prompt embeddings (5 per ICDR grade) into 5 unit-norm anchors."""
    c = np.asarray(concept_embeddings, dtype=np.float32).reshape(5, -1, concept_embeddings.shape[-1])
    anchors = c.mean(axis=1)
    return anchors / (np.linalg.norm(anchors, axis=-1, keepdims=True) + 1e-8)


def ovla_spatial_pool(
    patch_clip: torch.Tensor,
    patch_mae: torch.Tensor,
    concept_embeddings: torch.Tensor,
    tau_s: float = 16.0,
    top_k: int = 12,
    patch_g0_contrast: bool = False,
    desc_g0_contrast: bool = True,
):
    """Open-vocabulary lesion-guided spatial aggregation with G0 normal-anatomy contrast.

    Args:
        patch_clip: (B, N, 512) patch tokens from frozen RET-CLIP.
        patch_mae: (B, N, 1024) patch tokens from frozen RETFound-MAE.
        concept_embeddings: (25, 512) unit-norm embeddings for the 25 ICDR prompts.
        tau_s: Softmax sharpness temperature for spatial attention.
        top_k: Number of top-response patches for descriptor aggregation.
        patch_g0_contrast: Subtract peak G0 affinity in spatial attention (used for zero-shot localization).
        desc_g0_contrast: Subtract peak G0 affinity in spatial descriptor (default for downstream grading).

    Returns:
        lesion_mae: (B, 1024) unit-norm lesion-focused MAE descriptor.
        op_desc: (B, 72) compact open-vocabulary spatial statistics descriptor.
        weights: (B, N) normalized spatial attention weights.
    """
    p_clip = F.normalize(patch_clip, dim=-1)
    t_all = F.normalize(concept_embeddings, dim=-1)
    sim = torch.matmul(p_clip, t_all.t())  # (B, N, 25)

    sim_g0 = sim[..., :5].max(dim=-1).values
    sim_les = sim[..., 5:]  # (B, N, 20)
    attn_src = (sim_les - sim_g0.unsqueeze(-1)) if patch_g0_contrast else sim_les
    delta = (sim_les - sim_g0.unsqueeze(-1)) if desc_g0_contrast else sim_les

    patch_score = attn_src.max(dim=-1).values  # (B, N)
    weights = torch.softmax(tau_s * patch_score, dim=-1)
    lesion_mae = F.normalize(torch.bmm(weights.unsqueeze(1), patch_mae).squeeze(1), dim=-1)

    k = min(top_k, delta.shape[1])
    topk_vals = torch.topk(delta, k=k, dim=1).values.mean(dim=1)  # (B, 20)
    mean_vals = delta.mean(dim=1)                                  # (B, 20)
    max_vals = delta.max(dim=1).values                             # (B, 20)
    grade_max = torch.stack([sim[..., 5 * g : 5 * (g + 1)].max(dim=-1).values.max(dim=-1).values for g in range(5)], dim=-1)
    grade_mean = torch.stack([sim[..., 5 * g : 5 * (g + 1)].mean(dim=-1).mean(dim=-1) for g in range(5)], dim=-1)
    ent = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
    peak = weights.max(dim=-1, keepdim=True).values
    op_desc = torch.cat([topk_vals, mean_vals, max_vals, grade_max, grade_mean, ent, peak], dim=-1)
    return lesion_mae, op_desc, weights
