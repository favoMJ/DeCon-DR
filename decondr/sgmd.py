import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BLinear(nn.Module):
    def __init__(self, k: int, in_features: int, out_features: int):
        super().__init__()
        bound = 1.0 / np.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(k, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(k, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        k = shape[0]
        out = torch.bmm(x.reshape(k, -1, shape[-1]), self.weight) + self.bias
        return out.reshape(*shape[:-1], -1)


class BLayerNorm(nn.Module):
    def __init__(self, k: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(k, 1, dim))
        self.bias = nn.Parameter(torch.zeros(k, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.layer_norm(x, (x.shape[-1],), eps=self.eps).reshape(x.shape[0], -1, x.shape[-1])
        return (z * self.weight + self.bias).reshape_as(x)


class DeConDRHead(nn.Module):
    def __init__(
        self,
        k: int,
        grade_text_anchor: np.ndarray,
        h: int = 256,
        drop: float = 0.25,
        u_quad_scale: float = 0.38,
        use_ov: bool = True,
        use_quad: bool = True,
        use_ch_gate: bool = True,
        use_gs: bool = True,
        use_proto: bool = True,
        use_prompt_anchor: bool = True,
        use_clip: bool = True,
        use_mae: bool = True,
        op_dim: int = 72,
        share_q: bool = True,
    ):
        super().__init__()
        self.k = k
        self.u_quad_scale = u_quad_scale
        self.use_ov = use_ov and use_clip
        self.use_quad = use_quad
        self.use_ch_gate = use_ch_gate
        self.use_gs = use_gs and use_ch_gate
        self.use_proto = use_proto
        self.use_prompt_anchor = use_prompt_anchor and use_proto and use_clip
        self.use_clip = use_clip
        self.use_mae = use_mae
        self.share_q = share_q
        self.drop = nn.Dropout(drop)

        if use_clip:
            self.proj_c1, self.proj_c_ln = BLinear(k, 512, h), BLayerNorm(k, h)
            if use_quad and not share_q:
                self.proj_qc1, self.proj_qc_ln = BLinear(k, 512, h), BLayerNorm(k, h)
        if use_mae:
            self.proj_m1, self.proj_m_ln = BLinear(k, 1024, h), BLayerNorm(k, h)
            if use_quad and not share_q:
                self.proj_qm1, self.proj_qm_ln = BLinear(k, 1024, h), BLayerNorm(k, h)

        if self.use_ov:
            self.ov_d1 = nn.Dropout(0.30)
            self.ov_l1, self.ov_ln1 = BLinear(k, op_dim, 64), BLayerNorm(k, 64)
            self.ov_d2 = nn.Dropout(0.25)
            self.ov_l2, self.ov_ln2 = BLinear(k, 64, h), BLayerNorm(k, h)
            self.les_mix = nn.Parameter(torch.full((k, 1, 1), -0.6))
            self.ov_gate = nn.Parameter(torch.full((k, 1, 1), 0.35))

        if use_quad:
            in_q = (h * 2) if (use_clip and use_mae) else h
            self.qa_l1 = BLinear(k, in_q, h // 2)
            self.qa_l2 = BLinear(k, h // 2, 1)
            self.max_mix = nn.Parameter(torch.full((k, 1, 1), -0.8))
            init_qg = 0.08 if share_q else -1.2
            self.quad_gate_c = nn.Parameter(torch.full((k, 1, 1), init_qg))
            self.quad_gate_m = nn.Parameter(torch.full((k, 1, 1), init_qg))

        if use_clip and use_mae:
            if use_ch_gate:
                self.cg_l1 = BLinear(k, h * 3, h // 2)
                self.cg_l2 = BLinear(k, h // 2, h)
                self.orth_gate = nn.Parameter(torch.full((k, 1, 1), 0.35))
                self.inter_gate = nn.Parameter(torch.zeros(k, 1, 1))
            else:
                self.cat_l1, self.cat_ln = BLinear(k, h * 2, h), BLayerNorm(k, h)

        self.norm = BLayerNorm(k, h)
        self.cls_head = BLinear(k, h, 5)

        if use_proto:
            self.protos = nn.Parameter(torch.randn(k, 5, h) * 0.02)
            self.proto_scale = nn.Parameter(torch.full((k, 1, 1), 6.0))
            self.proto_mix = nn.Parameter(torch.full((k, 1, 1), 0.28))
            if self.use_prompt_anchor:
                tg = torch.tensor(grade_text_anchor, dtype=torch.float32).unsqueeze(0).expand(k, -1, -1).clone()
                self.register_buffer("t_grade", tg)
                self.prompt_ctx = nn.Parameter(torch.zeros(k, 5, 512))
                self.prompt_alpha = nn.Parameter(torch.full((k, 1, 1), 0.6))

    def pc(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj_c_ln(self.proj_c1(x)))

    def pm(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj_m_ln(self.proj_m1(x)))

    def pqc(self, x: torch.Tensor) -> torch.Tensor:
        return self.pc(x) if self.share_q else F.gelu(self.proj_qc_ln(self.proj_qc1(x)))

    def pqm(self, x: torch.Tensor) -> torch.Tensor:
        return self.pm(x) if self.share_q else F.gelu(self.proj_qm_ln(self.proj_qm1(x)))

    def ov_net(self, op: torch.Tensor) -> torch.Tensor:
        return self.ov_ln2(self.ov_l2(self.ov_d2(F.gelu(self.ov_ln1(self.ov_l1(self.ov_d1(op)))))))

    def get_prototypes(self):
        if not self.use_proto:
            return None
        if self.use_prompt_anchor:
            t_in = F.normalize(self.t_grade + 0.05 * self.prompt_ctx, dim=-1)
            ta = F.normalize(self.pc(t_in), dim=-1)
            alpha = torch.sigmoid(self.prompt_alpha)
            return F.normalize(alpha * ta + (1.0 - alpha) * self.protos, dim=-1)
        return F.normalize(self.protos, dim=-1)

    def head_logits(self, z: torch.Tensor):
        zn = F.normalize(z, dim=-1)
        pn = self.get_prototypes()
        lg = self.cls_head(self.drop(z))
        if self.use_proto and pn is not None:
            lg = lg + torch.sigmoid(self.proto_mix) * self.proto_scale * torch.bmm(zn, pn.transpose(1, 2))
        return lg, z, zn, pn

    def fuse_from_lesion(self, ha: torch.Tensor, h_les: torch.Tensor, h_ov=None):
        if not self.use_ch_gate:
            z = F.gelu(self.cat_ln(self.cat_l1(torch.cat([ha, h_les], dim=-1))))
        else:
            ha_n = F.normalize(ha, dim=-1)
            h_orth = (h_les - (h_les * ha_n).sum(dim=-1, keepdim=True) * ha_n) if self.use_gs else h_les
            inter = ha_n * F.normalize(h_orth, dim=-1)
            z = ha + torch.tanh(self.orth_gate) * h_orth + torch.tanh(self.inter_gate) * inter
        if h_ov is not None and self.use_ov:
            z = z + 0.25 * torch.tanh(self.ov_gate) * h_ov
        return self.head_logits(self.norm(z))

    def forward(self, cc, gm, lm, op, qc, qm, return_all: bool = False):
        if self.use_clip and not self.use_mae:
            hc = self.pc(cc)
            if self.use_ov:
                hc = hc + 0.25 * torch.tanh(self.ov_gate) * self.ov_net(op)
            if self.use_quad:
                hqc = self.pqc(qc)
                w = torch.softmax(self.qa_l2(F.gelu(self.qa_l1(hqc))), dim=2)
                qg = torch.tanh(self.quad_gate_c) if self.share_q else torch.sigmoid(self.quad_gate_c)
                hc = hc + qg * ((w * hqc).sum(2) + torch.sigmoid(self.max_mix) * hqc.max(2).values)
            lg, z, zn, pn = self.head_logits(self.norm(hc))
            return (lg, z, zn, pn, z, z, hc, None) if return_all else lg

        if self.use_mae and not self.use_clip:
            hm = self.pm(gm)
            if self.use_quad:
                hqm = self.pqm(qm)
                w = torch.softmax(self.qa_l2(F.gelu(self.qa_l1(hqm))), dim=2)
                qg = torch.tanh(self.quad_gate_m) if self.share_q else torch.sigmoid(self.quad_gate_m)
                hm = hm + qg * ((w * hqm).sum(2) + torch.sigmoid(self.max_mix) * hqm.max(2).values)
            lg, z, zn, pn = self.head_logits(self.norm(hm))
            return (lg, z, zn, pn, z, z, hm, None) if return_all else lg

        hc = self.pc(cc)
        if self.use_ov:
            a_les = torch.sigmoid(self.les_mix)
            gmix = (1.0 - a_les) * gm + a_les * lm
            h_ov = self.ov_net(op)
            hm = self.pm(F.normalize(gmix, dim=-1) if gm.norm(dim=-1).mean() < 1.5 else gmix) + 0.18 * torch.tanh(self.ov_gate) * h_ov
        else:
            hm = self.pm(gm)
            h_ov = None

        h_sty_q = None
        if self.use_quad:
            with torch.no_grad():
                if self.use_ch_gate:
                    g0 = torch.sigmoid(self.cg_l2(F.gelu(self.cg_l1(torch.cat([hc, hm, hc * hm], dim=-1)))))
                    l0, _, _, _ = self.fuse_from_lesion(hc, g0 * hm, h_ov)
                else:
                    l0, _, _, _ = self.fuse_from_lesion(hc, hm, h_ov)
                p0 = F.softmax(l0, dim=-1)
                u_ent = -(p0 * torch.log(p0.clamp_min(1e-7))).sum(dim=-1, keepdim=True) / np.log(5.0)

            hq_c, hq_m = self.pqc(qc), self.pqm(qm)
            if self.use_gs:
                an_q = F.normalize(hq_c, dim=-1)
                dot_q = (hq_m * an_q).sum(dim=-1, keepdim=True)
                hq_orth = hq_m - dot_q * an_q
                h_sty_q = (dot_q * an_q).mean(dim=2)
            else:
                hq_orth = hq_m
            w = torch.softmax(self.qa_l2(F.gelu(self.qa_l1(torch.cat([hq_c, hq_orth], dim=-1)))), dim=2)
            qc_agg = (w * hq_c).sum(2) + torch.sigmoid(self.max_mix) * hq_c.max(2).values
            qm_agg = (w * hq_orth).sum(2) + torch.sigmoid(self.max_mix) * hq_orth.max(2).values
            base_c = torch.tanh(self.quad_gate_c) if self.share_q else torch.sigmoid(self.quad_gate_c)
            base_m = torch.tanh(self.quad_gate_m) if self.share_q else torch.sigmoid(self.quad_gate_m)
            hc = hc + (base_c + self.u_quad_scale * (u_ent ** 2)) * qc_agg
            hm = hm + (base_m + 0.65 * self.u_quad_scale * (u_ent ** 2)) * qm_agg

        if self.use_ch_gate:
            g = torch.sigmoid(self.cg_l2(F.gelu(self.cg_l1(torch.cat([hc, hm, hc * hm], dim=-1)))))
            h_les = g * hm
            h_sty = ((1.0 - g) * hm) if h_sty_q is None else (0.5 * (1.0 - g) * hm + 0.5 * h_sty_q)
        else:
            h_les = hm
            h_sty = hm
        lg, z, zn, pn = self.fuse_from_lesion(hc, h_les, h_ov)
        return (lg, z, zn, pn, h_les, h_sty, hc, h_ov) if return_all else lg
