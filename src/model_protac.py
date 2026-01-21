import math
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        assert n_layers >= 1
        layers = []
        if n_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def pad_2d_tensors(xs: List[torch.Tensor], pad_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    xs: list of [L_i, D]
    returns:
      X: [B, Lmax, D]
      mask_valid: [B, Lmax] bool (True = valid)
    """
    B = len(xs)
    D = xs[0].shape[-1]
    Lmax = max(x.shape[0] for x in xs)
    out = xs[0].new_full((B, Lmax, D), float(pad_value))
    msk = torch.zeros((B, Lmax), dtype=torch.bool, device=xs[0].device)
    for i, x in enumerate(xs):
        L = x.shape[0]
        out[i, :L] = x
        msk[i, :L] = True
    return out, msk


class EGNNLayer(nn.Module):
    def __init__(self, d: int, edge_mlp_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d + 1, edge_mlp_dim),
            nn.SiLU(),
            nn.Linear(edge_mlp_dim, d),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(d, edge_mlp_dim),
            nn.SiLU(),
            nn.Linear(edge_mlp_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(d, d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        h: [N, d]
        x: [N, 3]
        edge_index: [2, E] (src, dst), directed or undirected ok
        """
        src, dst = edge_index[0], edge_index[1]  # j -> i (message from src to dst)

        hi = h[dst]  # [E,d]
        hj = h[src]  # [E,d]
        rij = x[dst] - x[src]  # [E,3]
        dij2 = (rij ** 2).sum(dim=-1, keepdim=True)  # [E,1]

        m_ij = self.edge_mlp(torch.cat([hi, hj, dij2], dim=-1))  # [E,d]
        m_ij = m_ij.to(h.dtype)

        # aggregate messages to dst nodes
        N = h.shape[0]
        agg = torch.zeros((N, h.shape[1]), device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, m_ij)

        # node update (residual + norm)
        h_new = self.node_mlp(torch.cat([h, agg], dim=-1))
        h = self.norm(h + h_new)

        # coord update
        c_ij = self.coord_mlp(m_ij)  # [E,1]
        dx = torch.zeros_like(x)
        dx.index_add_(0, dst, c_ij * rij)
        x = x + dx / (1.0 + torch.bincount(dst, minlength=N).float().unsqueeze(-1).clamp(min=1.0))

        return h, x


class EGNN(nn.Module):
    def __init__(self, d: int, n_layers: int = 4, edge_mlp_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList([EGNNLayer(d, edge_mlp_dim=edge_mlp_dim, dropout=dropout) for _ in range(n_layers)])

    def forward(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h, x = layer(h, x, edge_index)
        return h  # [N,d]


# -------------------------
# Main PROTAC model
# -------------------------
class ProtacFullModel(nn.Module):
    """
    Implements:
      EGNN (per conformer) -> attention over conformers -> fused A (nodes) and g_M (global)
      CrossAttn: P<-M and E<-M
      Evidence + cooperative fusion -> logits
    """
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg

        # ---- config shortcuts ----
        mcfg = cfg["model"]
        pcfg = cfg["protein"]
        gcfg = cfg["molecule"]
        acfg = cfg["attention"]
        ecfg = cfg["evidence"]
        fcfg = cfg["fusion"]

        self.dropout = float(mcfg.get("dropout", 0.1))

        # ---- protein projections ----
        in_dim = int(pcfg["in_dim"])          # 1280
        d = int(pcfg["proj_dim"])             # d_model
        self.d_model = d

        self.proj_res = nn.Linear(in_dim, d)  # residue emb -> d
        self.proj_z = nn.Linear(in_dim, d)    # protein embedding -> d
        self.proj_ln = nn.LayerNorm(d) if bool(pcfg.get("use_layernorm", True)) else nn.Identity()

        # ---- molecule encoder (atomic number -> emb -> EGNN) ----
        atom_emb_dim = int(gcfg.get("atom_emb_dim", 64))
        self.atom_emb = nn.Embedding(128, atom_emb_dim)  # atomic numbers usually < 118
        self.atom_proj = nn.Linear(atom_emb_dim, d)

        self.egnn = EGNN(
            d=d,
            n_layers=int(gcfg.get("egnn_layers", 4)),
            edge_mlp_dim=int(gcfg.get("edge_mlp_dim", 128)),
            dropout=float(gcfg.get("dropout", self.dropout)),
        )

        # conformer ensemble attention: pi_k = softmax(u^T g_M^k / T)
        self.attn_temperature = float(gcfg.get("attn_temperature", 1.0))
        self.u = nn.Parameter(torch.empty(d))
        nn.init.xavier_uniform_(self.u.view(1, -1))

        # props -> z_M
        props_dim = int(gcfg.get("props_dim", 9))
        props_hid = int(gcfg.get("props_mlp_hidden", 128))
        props_layers = int(gcfg.get("props_mlp_layers", 2))
        z_m_dim = int(gcfg.get("z_m_dim", 2 * d))  # often 2d
        self.props_mlp = MLP(props_dim, props_hid, props_hid, n_layers=props_layers, dropout=self.dropout)
        self.zm_proj = nn.Linear(d + props_hid, z_m_dim)

        # ---- cross attention blocks ----
        # MultiheadAttention with batch_first=True
        n_heads = int(acfg.get("n_heads", 4))
        self.attn_PM = nn.MultiheadAttention(d, n_heads, dropout=float(acfg.get("attn_dropout", self.dropout)), batch_first=True)
        self.attn_EM = nn.MultiheadAttention(d, n_heads, dropout=float(acfg.get("attn_dropout", self.dropout)), batch_first=True)

        self.attn_lnP = nn.LayerNorm(d) if bool(acfg.get("use_layernorm", True)) else nn.Identity()
        self.attn_lnE = nn.LayerNorm(d) if bool(acfg.get("use_layernorm", True)) else nn.Identity()

        # pool(C) -> b
        pool_mode = str(acfg.get("pool", "attn"))
        self.pool_mode = pool_mode
        if pool_mode == "attn":
            pool_hid = int(acfg.get("pool_attn_hidden", 128))
            self.pool_scorer = nn.Sequential(
                nn.Linear(d, pool_hid),
                nn.GELU(),
                nn.Linear(pool_hid, 1),
            )
        else:
            self.pool_scorer = None

        # ---- evidence heads ----
        # e = sigmoid(W b + b)
        self.evidence_P = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.evidence_E = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())

        self.lambda_align = float(ecfg.get("lambda_align", 0.5))
        self.lambda_evid = float(ecfg.get("lambda_evid", 0.01))

        # ---- cooperative fusion ----
        # beta = softplus(w^T z_M + b)
        self.beta_fc = nn.Linear(z_m_dim, 1)
        self.beta_act = nn.Softplus()

        # t0 = MLP([z_P; z_E; z_M])
        t0_in = d + d + z_m_dim
        t0_hidden = int(fcfg.get("t0_hidden", 512))
        t0_layers = int(fcfg.get("t0_layers", 2))
        self.t0_mlp = MLP(t0_in, t0_hidden, t0_hidden, n_layers=t0_layers, dropout=self.dropout)

        # t = MLP([u; t0]) -> logits
        final_in = d + t0_hidden
        final_hidden = int(fcfg.get("final_hidden", 256))
        final_layers = int(fcfg.get("final_layers", 2))
        self.head = MLP(final_in, final_hidden, 1, n_layers=final_layers, dropout=self.dropout)

    def _pool_residue(self, C: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        C: [B, L, d]
        valid_mask: [B, L] bool
        returns b: [B, d]
        """
        if self.pool_mode == "mean":
            w = valid_mask.float()
            denom = w.sum(dim=1, keepdim=True).clamp(min=1.0)
            return (C * w.unsqueeze(-1)).sum(dim=1) / denom
        elif self.pool_mode == "max":
            neg_inf = torch.finfo(C.dtype).min
            C2 = C.masked_fill(~valid_mask.unsqueeze(-1), neg_inf)
            return C2.max(dim=1).values
        else:
            # attn pooling
            score = self.pool_scorer(C).squeeze(-1)  # [B,L]
            neg_inf = torch.finfo(score.dtype).min
            score = score.masked_fill(~valid_mask, neg_inf)
            alpha = torch.softmax(score, dim=1)      # [B,L]
            return (C * alpha.unsqueeze(-1)).sum(dim=1)

    @staticmethod
    def _residue_importance(attn_w: torch.Tensor, q_valid: torch.Tensor) -> torch.Tensor:
        """
        attn_w: [B, Lq, Lk] (already averaged over heads by MHA)
        q_valid: [B, Lq] bool
        returns a: [B, Lq] normalized over valid residues
        """
        a = attn_w.max(dim=-1).values  # [B,Lq]
        # a = attn_w.mean(dim=-1)
        a = a.masked_fill(~q_valid, 0.0)
        denom = a.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return a / denom

    def forward(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        batch: output of your protac_collate
        returns: y_hat [B,1], logits [B,1], aux dict
        """
        device = next(self.parameters()).device

        # ----- proteins -----
        H_P = batch["H_P"].to(device)                # [B, Lp, 1280]
        H_E = batch["H_E"].to(device)                # [B, Le, 1280]
        z_P = batch["z_P"].to(device)                # [B, 1280]
        z_E = batch["z_E"].to(device)                # [B, 1280]
        H_P_mask = batch["H_P_mask"].to(device)      # [B, Lp] bool valid
        H_E_mask = batch["H_E_mask"].to(device)      # [B, Le] bool valid
        pocket_mask_P = batch["pocket_mask_P"].to(device)  # [B, Lp] bool (padded)
        pocket_mask_E = batch["pocket_mask_E"].to(device)  # [B, Le] bool

        # project to d
        H_Pd = self.proj_ln(self.proj_res(H_P))      # [B, Lp, d]
        H_Ed = self.proj_ln(self.proj_res(H_E))      # [B, Le, d]
        z_Pd = self.proj_z(z_P)                      # [B, d]
        z_Ed = self.proj_z(z_E)                      # [B, d]

        # ----- molecule (loop over batch and conformers; MVP stable) -----
        conformers: List[List[Dict[str, torch.Tensor]]] = batch["conformers"]
        props = batch["props"].to(device)            # [B, n_props]

        A_list = []   # fused node embeddings per sample: [Ni, d]
        g_list = []   # fused global per sample: [d]
        pi_list = []  # [K] per sample

        for i in range(len(conformers)):
            confs_i = conformers[i]
            if confs_i is None or len(confs_i) == 0:
                # Shouldn't happen if your dataloader raises on failure
                raise RuntimeError(f"Empty conformers at batch index {i}")

            Aks = []
            gks = []

            for conf in confs_i:
                pos = conf["pos"].to(device).float()             # [N,3]
                x_atom = conf["x"].to(device).long().clamp(0, 127)  # [N]
                edge_index = conf["edge_index"].to(device).long()   # [2,E]

                h0 = self.atom_proj(self.atom_emb(x_atom))       # [N,d]
                Ak = self.egnn(h0, pos, edge_index)              # [N,d]
                gk = Ak.mean(dim=0)                              # [d]
                Aks.append(Ak)
                gks.append(gk)

            G = torch.stack(gks, dim=0)                          # [K,d]
            # pi = softmax(u^T gk / T)
            logits_pi = (G * self.u.unsqueeze(0)).sum(dim=-1) / max(1e-6, self.attn_temperature)  # [K]
            pi = torch.softmax(logits_pi, dim=0)                 # [K]

            # fused node embeddings A = sum_k pi_k A^k
            # (assume same N across conformers, true for same mol)
            A = torch.zeros_like(Aks[0])
            for k in range(len(Aks)):
                A = A + pi[k] * Aks[k]
            g = (pi.unsqueeze(-1) * G).sum(dim=0)                # [d]

            A_list.append(A)
            g_list.append(g)
            pi_list.append(pi.detach())

        # pad molecule nodes for attention
        A_pad, A_valid = pad_2d_tensors(A_list, pad_value=0.0)   # [B, Nmax, d], [B, Nmax]
        key_padding_mask = ~A_valid                               # True=ignore for MHA

        # ----- z_M = concat(g_M, props_mlp(props)) -----
        gM = torch.stack(g_list, dim=0)                           # [B,d]
        pM = self.props_mlp(props)                                # [B, props_hid]
        z_M = self.zm_proj(torch.cat([gM, pM], dim=-1))            # [B, z_m_dim]

        # ----- CrossAttn: P<-M -----
        C_P, attn_w_P = self.attn_PM(
            query=H_Pd, key=A_pad, value=A_pad,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )  # C_P: [B,Lp,d], attn_w_P: [B,Lp,Nmax]
        C_P = self.attn_lnP(C_P)

        # ----- CrossAttn: E<-M -----
        C_E, attn_w_E = self.attn_EM(
            query=H_Ed, key=A_pad, value=A_pad,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )  # [B,Le,d], [B,Le,Nmax]
        C_E = self.attn_lnE(C_E)

        # ----- Pool to interaction embeddings b_P / b_E -----
        b_P = self._pool_residue(C_P, H_P_mask)                   # [B,d]
        b_E = self._pool_residue(C_E, H_E_mask)                   # [B,d]

        # ----- residue importance a_P/a_E and pocket coverage r_P/r_E -----
        a_P = self._residue_importance(attn_w_P, H_P_mask)        # [B,Lp] sum=1 over valid
        a_E = self._residue_importance(attn_w_E, H_E_mask)        # [B,Le]

        # r = sum(a * pocket_mask) in (0,1)
        r_P = (a_P * pocket_mask_P.float()).sum(dim=1)            # [B]
        r_E = (a_E * pocket_mask_E.float()).sum(dim=1)            # [B]

        # ----- Evidence calibration -----
        e_P = self.evidence_P(b_P)                                # [B,d] in (0,1)
        e_E = self.evidence_E(b_E)                                # [B,d]

        s_P = e_P.mean(dim=1)                                     # [B]
        s_E = e_E.mean(dim=1)                                     # [B]

        # ----- Cooperative fusion -----
        beta = self.beta_act(self.beta_fc(z_M)).squeeze(-1)       # [B] >=0
        gate = 1.0 + beta * (e_P * e_E).mean(dim=1)               # [B]
        u = b_P + b_E                                             # [B,d]
        u = u * gate.unsqueeze(-1)                                # [B,d]

        t0 = self.t0_mlp(torch.cat([z_Pd, z_Ed, z_M], dim=-1))     # [B,t0_hidden]
        t = self.head(torch.cat([u, t0], dim=-1))                  # [B,1] logits

        logits = t
        y_hat = torch.sigmoid(logits)

        aux = {
            "pi": pi_list,            # list of [K] tensors (cpu/detached)
            "r_P": r_P, "r_E": r_E,   # [B]
            "s_P": s_P, "s_E": s_E,   # [B]
            "e_P": e_P, "e_E": e_E,   # [B,d]
            "a_P": a_P, "a_E": a_E,   # [B,L]
            "beta": beta,             # [B]
        }
        aux.update({
            "attn_w_P": attn_w_P.detach(),  # [B,Lp,Nmax]
            "attn_w_E": attn_w_E.detach(),  # [B,Le,Nmax]
            "A_valid": A_valid.detach(),  # [B,Nmax]，可选：画图要裁掉 padding
        })
        return y_hat, logits, aux

    # -------------------------
    # losses (match your definition)
    # -------------------------
    def compute_losses(self, logits: torch.Tensor, y: torch.Tensor, aux: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        logits: [B,1]
        y: [B,1] float
        """
        # classification
        L_cls = F.binary_cross_entropy_with_logits(logits, y)

        # align: (mean(e)-r)^2 (we already stored s_P/s_E as mean(e))
        rP, rE = aux["r_P"], aux["r_E"]            # [B]
        sP, sE = aux["s_P"], aux["s_E"]            # [B]
        L_align = ((sP - rP) ** 2).mean() + ((sE - rE) ** 2).mean()

        # evidence regularization: mean(e*(1-e))
        eP, eE = aux["e_P"], aux["e_E"]
        L_evid = (eP * (1 - eP)).mean() + (eE * (1 - eE)).mean()

        # weights from config
        lam1 = float(self.lambda_align)
        lam2 = float(self.lambda_evid)
        L = L_cls + lam1 * L_align + lam2 * L_evid

        return {
            "L": L,
            "L_cls": L_cls,
            "L_align": L_align,
            "L_evid": L_evid,
        }
