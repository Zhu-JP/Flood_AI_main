import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from functools import partial
from timm.models.vision_transformer import PatchEmbed, Block
from torch.nn.utils.rnn import pack_padded_sequence


# ------------------------------- helpers -------------------------------

def exists(x):
    return x is not None


def get_empty_norms(era5_bands: int, era5l_bands: int, glofas_bands: int, hydroatlas_bands: int):
    """Return zero-mean / unit-std placeholders when per-source norms are not provided."""
    return {
        "era5": (torch.zeros((1, 1, era5_bands, 1, 1)), torch.ones((1, 1, era5_bands, 1, 1))),
        "era5_land": (torch.zeros((1, 1, era5l_bands, 1, 1)), torch.ones((1, 1, era5l_bands, 1, 1))),
        "glofas": (torch.zeros((1, 1, glofas_bands, 1, 1)), torch.ones((1, 1, glofas_bands, 1, 1))),
        "hydroatlas_basin": (torch.zeros((1, hydroatlas_bands, 1, 1)), torch.ones((1, hydroatlas_bands, 1, 1))),
        "dem": (torch.zeros((1, 1, 1, 1)), torch.ones((1, 1, 1, 1))),
        "hand": (torch.zeros((1, 1, 1, 1)), torch.ones((1, 1, 1, 1))),
        "s1": (torch.zeros((1, 2, 1, 1)), torch.ones((1, 2, 1, 1))),
    }


# ------------------------------- core blocks -------------------------------

class ConvLayer(nn.Module):
    """
    Conv -> Norm -> ReLU (optionally conditioned via FiLM-like scale/shift per block).
    """
    def __init__(
        self,
        nkernels,
        norm="batch",
        k=3,
        s=1,
        p=1,
        n_groups=4,
        last_relu=True,
        padding_mode="reflect",
        cond_dim=None,
        cond_norm_affine=None,
    ):
        super().__init__()
        self.mlp = None
        layers, out_dim, self.norm_then_relu = [], [], []

        # normalization factory
        if norm == "batch":
            nl = nn.BatchNorm2d
            default_use_affine = True
        elif norm == "instance":
            nl = nn.InstanceNorm2d
            default_use_affine = False
        elif norm == "group":
            nl = lambda num_feats, affine: nn.GroupNorm(num_channels=num_feats, num_groups=n_groups, affine=affine)
            default_use_affine = True
        else:
            nl = None

        for i in range(len(nkernels) - 1):
            layers.append(
                nn.Conv2d(
                    in_channels=nkernels[i],
                    out_channels=nkernels[i + 1],
                    kernel_size=k,
                    padding=p,
                    stride=s,
                    padding_mode=padding_mode,
                )
            )
            out_dim.append(nkernels[i + 1])

            if nl is not None:
                is_norm_then_relu = last_relu or i < len(nkernels) - 2
                use_affine = cond_norm_affine if (exists(cond_dim) and exists(cond_norm_affine) and is_norm_then_relu) else default_use_affine
                layers.append(nl(nkernels[i + 1], affine=use_affine))

            uses_relu = last_relu or (i < len(nkernels) - 2)
            if uses_relu:
                layers.append(nn.ReLU())

            self.norm_then_relu.append(exists(nl) and uses_relu)

        self.conv = nn.Sequential(*layers)

        # Per-norm FiLM MLPs (only for layers that are followed by ReLU)
        if exists(cond_dim):
            self.mlp = nn.ModuleList(
                [
                    nn.Sequential(nn.ReLU(), nn.Linear(cond_dim, dim_out * 2))
                    for idx, dim_out in enumerate(out_dim)
                    if self.norm_then_relu[idx]
                ]
            )

    def forward(self, x, cond=None):
        # Compute FiLM parameters once per normalized layer
        scale_shift = None
        if exists(self.mlp) and exists(cond):
            cond = [layer(cond) for layer in self.mlp]
            cond = [rearrange(c.flatten(start_dim=1), "b c -> b c 1 1") for c in cond]
            scale_shift = [c.chunk(2, dim=1) for c in cond]

        idx = 0
        for layer in self.conv:
            x = layer(x)
            is_norm = any(isinstance(layer, norm) for norm in (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm))
            if exists(scale_shift) and is_norm and idx < len(self.norm_then_relu) and self.norm_then_relu[idx]:
                scale, shift = scale_shift[idx]
                reps = int(x.shape[0] // shift.shape[0])
                x = x * (scale.repeat(reps, 1, 1, 1) + 1) + shift.repeat(reps, 1, 1, 1)
                idx += 1
        return x


class PositionalEncoder(nn.Module):
    """Sinusoidal positional encoding (broadcast-friendly, with optional channel repetition)."""
    def __init__(self, d, T=1000, repeat=None, offset=0):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat
        self.register_buffer("denom", torch.pow(torch.tensor(float(T)), 2 * (torch.arange(offset, offset + d).float() // 2) / d))
        self._moved = False

    def forward(self, batch_positions):
        if isinstance(batch_positions, int):
            batch_positions = torch.arange(batch_positions, device=self.denom.device).view(1, -1, 1)
        if not self._moved:
            self.denom = self.denom.to(batch_positions.device)
            self._moved = True
        sinusoid = batch_positions[:, :, None] / self.denom[None, None, :]
        sinusoid[:, :, 0::2] = torch.sin(sinusoid[:, :, 0::2])
        sinusoid[:, :, 1::2] = torch.cos(sinusoid[:, :, 1::2])
        if self.repeat is not None:
            sinusoid = torch.cat([sinusoid for _ in range(self.repeat)], dim=-1)
        return sinusoid


class ScaledDotProductAttention(nn.Module):
    """Standard scaled dot-product attention with optional dropout."""
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, pad_mask=None, return_comp=False):
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        comp = attn if return_comp else None
        attn = self.dropout(self.softmax(attn))
        out = torch.matmul(attn, v)
        if return_comp:
            return out, attn, comp
        return out, attn


class MultiHeadAttention(nn.Module):
    """Input-independent multi-head attention heads as in LTAE."""
    def __init__(self, n_head, d_k, d_in, use_dropout=True):
        super().__init__()
        self.n_head, self.d_k, self.d_in = n_head, d_k, d_in
        self.Q = nn.Parameter(torch.zeros((n_head, d_k)))
        nn.init.normal_(self.Q, mean=0, std=np.sqrt(2.0 / d_k))
        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=np.sqrt(2.0 / d_k))
        self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_dropout=(0.1 if use_dropout else 0.0))

    def forward(self, v, pad_mask=None, return_comp=False):
        n_head, d_k, d_in = self.n_head, self.d_k, self.d_in
        B, T, _ = v.size()
        q = torch.stack([self.Q for _ in range(B)], dim=1).view(-1, d_k)  # (n*b) x d_k
        k = self.fc1_k(v).view(B, T, n_head, d_k).permute(2, 0, 1, 3).contiguous().view(-1, T, d_k)
        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))
        v = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(n_head * B, T, -1)

        if return_comp:
            out, attn, comp = self.attention(q, k, v, pad_mask=pad_mask, return_comp=True)
        else:
            out, attn = self.attention(q, k, v, pad_mask=pad_mask, return_comp=False)

        attn = attn.view(n_head, B, 1, T).squeeze(2)
        out = out.view(n_head, B, 1, d_in // n_head).squeeze(2)

        if return_comp:
            return out, attn, comp
        return out, attn


class TemporalEncoder(nn.Module):
    """
    Temporal encoder with optional positional encoding and multi-head attention over time,
    followed by a linear projection.

    Args:
        in_channels (int): Feature dim D of the input (last dimension).
        n_head (int): Number of attention heads.
        d_k (int): Per-head key/query dimension used by MultiHeadAttention.
        dropout (float): Dropout rate after the MLP projection.
        d_model (int): Internal model dim fed into MultiHeadAttention (often n_head * d_k or similar).
        T (int): Max time length for positional encoding (if used).
        positional_encoding (bool): Whether to add a positional encoding.
        use_dropout (bool): Whether attention uses dropout internally (passed to MultiHeadAttention).

    Input:
        x: FloatTensor of shape [B, T, P, D]
        lengths (optional): Long/IntTensor of shape [B], each entry = valid time length for that sample.
                            If None, attend over all T steps (subject to pad_mask).
        batch_positions (optional): LongTensor of shape [B, T] giving absolute positions; only used
                                    if positional_encoding is enabled.
        pad_mask (optional): BoolTensor of shape [B, T] (True = mask/ignore), or already expanded
                             to [B*P, T]. Will be OR-combined with the mask derived from lengths.

    Output:
        out: FloatTensor of shape [B, P, in_channels]
    """
    def __init__(
        self,
        in_channels: int = 128,
        n_head: int = 16,
        d_k: int = 4,
        dropout: float = 0.2,
        d_model: int = 256,
        T: int = 1000,
        positional_encoding: bool = True,
        use_dropout: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.n_head = n_head
        self.d_model = d_model

        # Positional encoder works per head channel dim (as in your reference)
        self.positional_encoder = (
            PositionalEncoder(self.d_model // n_head, T=T, repeat=n_head)
            if positional_encoding else None
        )

        self.attention_heads = MultiHeadAttention(
            n_head=n_head, d_k=d_k, d_in=self.d_model, use_dropout=use_dropout
        )

        # Normalize across channels before attention, same as your original
        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=in_channels)

        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Linear(self.d_model, in_channels)

    def _pad_from_lengths(self, lengths: torch.Tensor, T: int, device: torch.device) -> torch.Tensor:
        """
        Build a [B, T] boolean mask from per-sample lengths.
        True = pad/ignore; False = keep.
        """
        # shape: [T]
        t = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        # lengths: [B] -> [B, 1]; mask positions >= length
        mask = t >= lengths.clamp(min=0).long().unsqueeze(1)  # [B, T], bool via broadcast
        return mask

    def forward(
        self,
        x: torch.Tensor,
        batch_positions: torch.Tensor = None,
        lengths: torch.Tensor = None,
        pad_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        x: [B, T, P, D]
        lengths: [B] or None
        batch_positions: [B, T] or None (used only if positional_encoder is not None)
        pad_mask: [B, T] or [B*P, T], True = mask/ignore
        """
        B, T, P, D = x.shape
        assert D == self.in_channels, f"in_channels={self.in_channels}, but got D={D}"

        device = x.device

        # ---- Build/merge key-padding mask over time ----
        time_mask = None
        if lengths is not None:
            assert lengths.shape == (B,), f"lengths must be [B], got {lengths.shape}"
            time_mask = self._pad_from_lengths(lengths.to(device), T, device)  # [B, T] (bool)

        if pad_mask is not None:
            # Accept [B, T] or [B*P, T]; normalize to [B, T] first if needed.
            if pad_mask.dim() == 2 and pad_mask.shape == (B * P, T):
                # Will OR after expansion; keep as is and mark a flag
                pad_mask_bp = pad_mask.to(device)
                # We'll combine after expansion below
            else:
                assert pad_mask.shape == (B, T), f"pad_mask must be [B, T] or [B*P, T], got {pad_mask.shape}"
                pad_mask_b = pad_mask.to(device)
                # Combine [B, T]
                time_mask = pad_mask_b if time_mask is None else (time_mask | pad_mask_b)
                pad_mask_bp = None
        else:
            pad_mask_bp = None

        # ---- Reshape to merge batch & position for time-attention ----
        # x: [B, T, P, D] -> [B, P, T, D] -> [B*P, T, D]
        out = x.permute(0, 2, 1, 3).contiguous().view(B * P, T, D)
        # GroupNorm expects [N, C, L] so permute to [B*P, D, T], norm, then back
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)  # [B*P, T, D]

        # ---- Positional encoding (if provided) ----
        if self.positional_encoder is not None and batch_positions is not None:
            # batch_positions: [B, T] -> expand to [B, P, T] -> [B*P, T]
            bp = batch_positions.unsqueeze(1).expand(B, P, T).contiguous().view(B * P, T)
            out = out + self.positional_encoder(bp)  # expects [B*P, T, d_per_head*heads] == [B*P, T, d_model]

        # ---- Expand mask(s) to [B*P, T] ----
        final_pad = None
        if time_mask is not None:
            # [B, T] -> [B, P, T] -> [B*P, T]
            final_pad = time_mask.unsqueeze(1).expand(B, P, T).contiguous().view(B * P, T)

        if pad_mask_bp is not None:
            final_pad = pad_mask_bp if final_pad is None else (final_pad | pad_mask_bp)

        # ---- Multi-head attention over time ----
        # Expected signature: out, attn = self.attention_heads(out, pad_mask=final_pad)
        out, _ = self.attention_heads(out, pad_mask=final_pad)  # [B*P, T, d_model]

        # ---- Temporal aggregation to a single vector per (b, p) ----
        # Your original flattens time then projects; we'll follow that exactly:
        # [B*P, T, d_model] -> [T, B*P, d_model] -> flatten to [B*P, T*d_model] -> Linear -> [B*P, in_channels]
        out = out.permute(1, 0, 2).contiguous().view(B * P, -1)
        out = self.dropout(self.mlp(out))  # [B*P, in_channels]

        # ---- Restore to [B, P, D_out] ----
        out = out.view(B, P, -1)  # [B, P, in_channels]
        return out

class RecDecoder(nn.Module):
    """Simple upsampling decoder with FiLM-ready residual convs."""
    def __init__(self, args, num_upsamples, out_dim):
        super().__init__()
        self.conv1 = ConvLayer(
            nkernels=[args.emb_dim, args.cond_dim],
            norm='group',
            padding_mode='reflect',
            cond_dim=args.cond_dim,
            cond_norm_affine=None,
        )
        self.ups = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest"),
                                                nn.Conv2d(args.cond_dim, args.cond_dim, 3, padding=1)) for _ in range(num_upsamples)])
        self.conv2 = nn.Conv2d(in_channels=args.cond_dim, out_channels=out_dim, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        for up in self.ups:
            x = up(x)
        return self.conv2(x)


class CoarseEncoder(nn.Module):
    """Token mixer over coarse temporal tokens and variable tokens + statics."""
    def __init__(self, args, num_patches):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, args.emb_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, args.emb_dim), requires_grad=False)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList([Block(args.emb_dim, 4, 4, qkv_bias=True, norm_layer=norm_layer) for _ in range(4)])
        self.temporal_encoder = TemporalEncoder(in_channels=args.emb_dim, d_model=args.emb_dim, n_head=4, dropout=args.dropout)
        self.weather_encoder = TemporalEncoder(in_channels=args.emb_dim, d_model=args.emb_dim, n_head=4, dropout=args.dropout)
        self.norm = norm_layer(args.emb_dim)

    def forward(self, t_c_emb, w_c_emb, statics_emb, lengths):
        B, T, P, _ = t_c_emb.shape
        _, Tw, _, _ = w_c_emb.shape

        # No padding/missing-data handling: no pad masks
        t_pos = (
            torch.arange(0, T).reshape((1, T)).repeat((B, 1)).to(t_c_emb.device)
        )
        w_pos = (
            torch.arange(0, Tw).reshape((1, Tw)).repeat((B, 1)).to(t_c_emb.device)
        )

        th_x = self.temporal_encoder(t_c_emb, t_pos, lengths=None, pad_mask=None)
        wh_x = self.weather_encoder(w_c_emb, w_pos, lengths=lengths, pad_mask=None)

        cls_tokens = (self.cls_token + self.pos_embed[:, :1, :]).expand(B, -1, -1)
        h_x = th_x + wh_x + statics_emb + self.pos_embed[:, 1:, :]
        h_x = torch.cat((cls_tokens, h_x), dim=1)

        for blk in self.blocks:
            h_x = blk(h_x)
        h_x = self.norm(h_x)
        return h_x[:, 1:, :]  # drop cls


class FineDecoder(nn.Module):
    """ViT-style token mixing followed by a reconstruction head into HxW map."""
    def __init__(self, args, num_patches):
        super().__init__()
        self.num_patches = num_patches
        self.fc_in = nn.Linear(2 * args.emb_dim, args.emb_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, args.emb_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, args.emb_dim), requires_grad=False)
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.ModuleList([Block(args.emb_dim, 4, 4, qkv_bias=True, norm_layer=norm_layer) for _ in range(4)])
        self.norm = norm_layer(args.emb_dim)
        self.pred = RecDecoder(args, num_upsamples=4, out_dim=2)

    def forward(self, x):
        x = self.fc_in(x)
        B, P, D = x.shape
        x = x + self.pos_embed[:, 1:, :]
        cls_tokens = (self.cls_token + self.pos_embed[:, :1, :]).expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x[:, 1:, :])

        s1_np = int(self.num_patches ** 0.5)
        h = x.reshape(B, s1_np, s1_np, -1).permute(0, 3, 1, 2).contiguous()
        pred = self.pred(h)
        return pred, x


class S1FeatureExtractor(nn.Module):
    """
    Lightweight S1 feature bank (polarization ratio, texture, second_order).
    Input: normalized S1 (B,2,H,W) and raw S1 (B,2,H,W). Output: (B,6,H,W).
    """
    def __init__(self, emb_dim, in_channels=2, patch_size=16):
        super().__init__()
        self.register_buffer("sobel_x", torch.tensor([[[[1, 0, -1],[2, 0, -2],[1, 0, -1]]]], dtype=torch.float32))
        self.register_buffer("sobel_y", torch.tensor([[[[1, 2, 1],[0, 0, 0],[-1, -2, -1]]]], dtype=torch.float32))

    @staticmethod
    def compute_polar_ratio(vv, vh):
        """VH/VV with a small epsilon for stability."""
        eps = 1e-6
        ratio = vh / (vv + eps)
        zero_mask = (vv == 0) | (vh == 0)
        ratio[zero_mask] = 0
        return ratio

    def compute_texture(self, channel, window_size=7):
        """Local standard deviation as a proxy for texture."""
        ones = torch.ones(1, 1, window_size, window_size, dtype=channel.dtype, device=channel.device)
        local_sum = F.conv2d(channel, ones, padding=window_size // 2)
        local_sq_sum = F.conv2d(channel ** 2, ones, padding=window_size // 2)
        count = float(window_size ** 2)
        means = local_sum / count
        stds = torch.sqrt((local_sq_sum - 2 * means * local_sum + count * means ** 2) / max(count - 1, 1.0))
        stds[torch.isnan(stds)] = 0
        return stds

    def compute_second_order_polar_features(self, vv, vh):
        """
        output：
                - 'vv2_plus_vh2':      VV² + VH²
                - 'vv_plus_vh_square': (VV + VH)²
        """
        vv2 = vv ** 2
        vh2 = vh ** 2
        vv_plus_vh = vv + vh
        zero_mask = (vv == 0) | (vh == 0)

        feat1 = vv2 + vh2
        feat1 = feat1.masked_fill(zero_mask, 0)

        feat2 = (vv_plus_vh) ** 2
        feat2 = feat2.masked_fill(zero_mask, 0)

        return {
            'vv2_plus_vh2': feat1,
            'vv_plus_vh_square': feat2,
        }

    def forward(self, s1_norm, s1_raw):
        vv = s1_raw[:, 0:1, :, :]
        vh = s1_raw[:, 1:2, :, :]
        vv_norm = s1_norm[:, 0:1, :, :]
        vh_norm = s1_norm[:, 1:2, :, :]

        polar_ratio = self.compute_polar_ratio(vv, vh)          # [B,1,H,W]
        vv_texture = self.compute_texture(vv_norm)              # [B,1,H,W]

        second_order = self.compute_second_order_polar_features(vv, vh)
        vv2_plus_vh2 = second_order['vv2_plus_vh2']
        vv_plus_vh_square = second_order['vv_plus_vh_square']

        features = torch.cat([vv_norm, vh_norm, polar_ratio, vv_texture, vv2_plus_vh2, vv_plus_vh_square], dim=1)  # [B,6,H,W]
        return features


# ------------------------------- full model -------------------------------

class Model(nn.Module):
    """
    End-to-end model:
      (1) Build coarse temporal & variable tokens from ERA5/ERA5-land/GLOFAS.
      (2) Fuse with static context (HydroATLAS, DEM, land/sea indicator).
      (3) Inject fine S1-local cues and decode to a 224x224 2-class map.
    Missing-data handling is intentionally removed; inputs are assumed valid.
    """
    def __init__(self, args, norms):
        super().__init__()

        # modality specs
        self.era5_keys = args.era5_keys
        self.era5_land_keys = args.era5_land_keys
        self.glofas_keys = args.glofas_keys
        self.hydroatlas_keys = args.hydroatlas_keys
        self.weather_window = args.weather_window
        self.nan_impute_val = 'zero'

        # patching layouts
        self.s1_patch_size = 16
        self.c_patch_size = 4
        self.s1_np = 224 // self.s1_patch_size
        self.c_np = 32 // self.c_patch_size

        # dynamic channel counts
        t_coarse_in = len(self.era5_keys) + len(self.era5_land_keys) + len(self.glofas_keys)   # e.g., 26
        w_coarse_in = 4                                                         # e.g., 20
        static_in = len(self.hydroatlas_keys) + 2  # DEM context (1) + land/sea (1)
        fine_in = 9  # S1 bank (6) + DEM local (1) + HAND (1) + land/sea local (1)

        # embeddings
        self.t_coarse_patch_embed = PatchEmbed(32, self.c_patch_size, t_coarse_in, args.emb_dim)
        self.w_coarse_patch_embed = PatchEmbed(32, self.c_patch_size, w_coarse_in, args.emb_dim)
        self.static_patch_embed = PatchEmbed(32, self.c_patch_size, static_in, args.emb_dim)
        self.fine_patch_embed = PatchEmbed(224, self.s1_patch_size, fine_in, args.emb_dim)

        # encoders / decoders
        self.coarse_encoder = CoarseEncoder(args, self.t_coarse_patch_embed.num_patches)
        self.fine_decoder = FineDecoder(args, self.s1_np * self.s1_np)
        self.s1_extractor = S1FeatureExtractor(args.emb_dim // 4, 2, self.s1_patch_size)

        # register norms for all sources (fallback to empty norms)
        empty_norms = get_empty_norms(len(self.era5_keys), len(self.era5_land_keys), len(self.glofas_keys), len(self.hydroatlas_keys))
        for key in ["era5", "era5_land", "hydroatlas_basin", "glofas", "dem", "s1", "hand"]:
            mean, std = norms.get(key, empty_norms[key])
            self.register_buffer(f"{key}_mean", mean)
            self.register_buffer(f"{key}_std", std)

        self.dropout = getattr(args, "dropout", 0.0)
        self.emb_dim = args.emb_dim
        self.cond_dim = args.cond_dim

    # --------- data preparation ---------

    def _normalize(self, ex, key, suffix=None):
        """Standardize a source by registered (mean,std); returns a float tensor or None."""
        ex_key = f"{key}_{suffix}" if suffix is not None else key
        if ex_key not in ex:
            return None
        data = ex[ex_key]
        mean = getattr(self, f"{key}_mean")
        std = getattr(self, f"{key}_std")
        return (data - mean) / std

    def impute_nans(self, t: torch.Tensor | None):
        if t is not None:
            nan_mask = torch.isnan(t)
            t[nan_mask] = 0
            if self.nan_impute_val == "zero":
                pass  # already done
            elif self.nan_impute_val == "instance_mean":
                # Different mean per batch instance and channel,
                # but channel is in a different position for different data shapes
                if len(t.shape) == 5:
                    dim = (1, 3, 4)
                else:
                    dim = (2, 3)
                val = torch.nanmean(t, dim=dim, keepdim=True)
                t += nan_mask * val
            return t

    def derive_landsea(self, dem):
        if dem is not None:
            return ~torch.isnan(dem)
        else:
            return None

    def _prepare_inputs(self, ex):
        """Normalize all modalities and construct auxiliary channels (no missing-data logic)."""
        era5 = self._normalize(ex, "era5")
        era5l = self._normalize(ex, "era5_land")
        glofas = self._normalize(ex, "glofas")
        hydro = self._normalize(ex, "hydroatlas_basin")
        dem_ctx = self._normalize(ex, "dem", "context")
        dem_loc = self._normalize(ex, "dem", "local")
        hand = self._normalize(ex, "hand")
        s1 = self._normalize(ex, "s1")
        s1_raw = ex["s1"]  # raw S1 (unnormalized) needed for ratio/texture

        landsea_ctx = self.derive_landsea(dem_ctx)
        landsea_loc = self.derive_landsea(dem_loc)

        # These inputs might have nan
        era5 = self.impute_nans(era5)
        era5l = self.impute_nans(era5l)
        glofas = self.impute_nans(glofas)
        hydro = self.impute_nans(hydro)
        dem_ctx = self.impute_nans(dem_ctx)
        dem_loc = self.impute_nans(dem_loc)
        hand = self.impute_nans(hand)
        s1 = self.impute_nans(s1)
        s1_raw = self.impute_nans(s1_raw)


        return era5, era5l, glofas, hydro, dem_ctx, dem_loc, hand, s1, s1_raw, landsea_ctx, landsea_loc

    # --------- forward ---------

    def _build_coarse_tokens(self, era5, era5l, glofas, weather_pred):
        """Assemble coarse temporal and variable tokens from dynamic meteorology."""
        # concat over channel axis -> [B, T, C_total, H, W]
        x = torch.cat([era5, era5l, glofas], dim=2)
        B, T, C, H, W = x.shape
        Tw = weather_pred.shape[1]
        weather_pred = weather_pred.view(B, Tw, H, W, 4).view(B * Tw, H, W, 4).permute(0, 3, 1, 2)

        # variable-token view: [B*C, T, H, W] -> embed days as input channels
        w_emb = self.w_coarse_patch_embed(weather_pred).view(B, Tw, -1, self.emb_dim)

        # temporal-token view: [B*T, C, H, W] -> embed channels as input channels
        t_tokens = x.view(B * T, C, H, W)
        t_emb = self.t_coarse_patch_embed(t_tokens).view(B, T, -1, self.emb_dim)
        return t_emb, w_emb

    def forward(self, ex):
        # infer spatial batch shape from any available local source
        for k in ["s1", "dem_local", "hand"]:
            if k in ex:
                B, _, _, _ = ex[k].shape
                break

        # normalize and collect features
        era5, era5l, glofas, hydro, dem_ctx, dem_loc, hand, s1, s1_raw, landsea_ctx, landsea_loc = self._prepare_inputs(ex)

        # weather sequences (packed LSTM over 32x32 cells)
        weather_pred, lengths = ex["weather_pred"], ex["lengths"]

        # coarse tokens
        t_c_emb, w_c_emb = self._build_coarse_tokens(era5, era5l, glofas, weather_pred)

        # statics over context
        static_ctx = torch.cat([hydro, dem_ctx, landsea_ctx], dim=1)  # [B, C_static, 32,32]
        static_emb = self.static_patch_embed(static_ctx)              # [B, P_ctx, emb_dim]

        # fuse coarse + statics + weather
        coarse_h = self.coarse_encoder(t_c_emb, w_c_emb, static_emb, lengths)  # [B, P_ctx, emb_dim]
        coarse_h = coarse_h.view(B, self.c_np, self.c_np, -1).permute(0, 3, 1, 2).contiguous()  # [B, emb, 8,8]
        coarse_h = F.interpolate(coarse_h, size=(self.s1_np, self.s1_np), mode="nearest")       # [B, emb, 14,14]
        coarse_h = coarse_h.view(B, coarse_h.shape[1], self.s1_np * self.s1_np).permute(0, 2, 1)  # [B, P_fine, emb]

        # fine S1 bank + local statics at 224x224
        s1_feats = self.s1_extractor(s1, s1_raw)  # [B,5,224,224]
        fine_local = torch.cat([s1_feats, dem_loc, hand, landsea_loc], dim=1)  # [B,9,224,224]
        fine_emb = self.fine_patch_embed(fine_local)                            # [B, P_fine, emb]

        # concatenate coarse+fine tokens and decode
        fine_tokens = torch.cat([coarse_h, fine_emb], dim=-1)  # [B, P_fine, 2*emb]
        pred, _ = self.fine_decoder(fine_tokens)               # [B, 2, 224, 224]

        return pred

