# Explicit Semantics-Guided Semantic Communication System for MLLM-Based Wildfire Monitoring
# Last modified: 2026-12-22
"""Prior-Conditioned Codec (PCC, Sec. III-D) on the SwinJSCC backbone.

Teacher (ESG-SC teacher; also provides the large GCS decoder f_d):
  SwinJSCC-base encoder and decoder, initialized from the official w/ SA&RA checkpoint, with
  - fixed-order nested latent channels: patch i transmits its first c_i of the C = 320 channels, so that the channel
    mask follows from the allocation and is never transmitted (Sec. III-D-1);
  - the SNR and rate modulation networks of SwinJSCC, the latter driven by the average rate cbar (no channel mask);
  - the prior-conditioned modulation (21) at the encoder output and the decoder input, zero-initialized so that training
    starts from the pretrained codec (Sec. III-D-2).
Student (lightweight UAV encoder f_e, Sec. III-D-3): convolutional stem to H/4, two Swin stages at H/8 (128 channels) and
H/16 (192 channels), a linear projection to the teacher latent and the modulation (21).
The Swin blocks and the modulation networks are imported from the official SwinJSCC code (see README.md).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from esgsc.paths import add_swinjscc_to_path, swinjscc_ckpt

add_swinjscc_to_path()
from net.encoder import SwinJSCC_Encoder, SwinTransformerBlock  # noqa: E402
from net.decoder import SwinJSCC_Decoder  # noqa: E402

D_LAT = 320            # latent channels per patch C (last Swin stage width)
PATCH = 16             # latent patch size
OFFICIAL = swinjscc_ckpt()
MODEL = "SwinJSCC_w/_SAandRA"


def _enc_kwargs(img=(256, 256)):
    return dict(model=MODEL, img_size=img, patch_size=2, in_chans=3, embed_dims=[128, 192, 256, 320], depths=[2, 2, 6, 2],
                num_heads=[4, 6, 8, 10], C=None, window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                norm_layer=nn.LayerNorm, patch_norm=True)


def _dec_kwargs(img=(256, 256)):
    return dict(model=MODEL, img_size=img, embed_dims=[320, 256, 192, 128], depths=[2, 6, 2, 2], num_heads=[10, 8, 6, 4],
                C=None, window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm, patch_norm=True)


class PriorFiLM(nn.Module):
    """Feature-wise modulation (21): y * (1 + g) + b with [g, b] = MLP(z); the last layer starts at zero."""

    def __init__(self, n_in, dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, y, cond):
        g, b = self.net(cond).chunk(2, dim=-1)
        return y * (1 + g) + b


def cond_tokens(prior, c, snr_db, cbar):
    """Conditioning vectors z_i = [a_i, c_i / C, gamma_dB / 20, cbar / 192] of Sec. III-D-2.

    prior, c: (B, L) per patch; snr_db, cbar: (B,). Returns (B, L, 4)."""
    B, L = prior.shape
    s = (snr_db.float() / 20.0)[:, None].expand(B, L)
    r = (cbar.float() / 192.0)[:, None].expand(B, L)
    return torch.stack([prior.float(), c.float() / D_LAT, s, r], dim=-1)


def channel_mask(c, d=D_LAT):
    """Mask M(c) of Sec. II-A: c (B, L) channels per patch -> (B, L, d) mask selecting the first c_i channels."""
    return (torch.arange(d, device=c.device)[None, None, :] < c[:, :, None]).float()


def awgn(y, mask, snr_db, noise=None):
    """Analog transmission of the selected latent entries over AWGN (Sec. II-B).

    Pairs of selected reals form one complex symbol; division by sqrt(2p), with p the mean squared selected entry,
    gives unit average power per complex symbol, and the receiver undoes it with the 16-bit factor of the RSD packet.
    The complex noise has variance 1/gamma, i.e. 1/(2 gamma) per real entry. snr_db: (B,). Returns the received latent at
    the original scale with the unselected entries zero-filled, and the standardized noise used."""
    p = (y.pow(2) * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)      # per-sample power per real entry
    scale = torch.sqrt(2 * p).clamp_min(1e-8)[:, None, None]
    sigma = torch.sqrt(1.0 / (2 * 10 ** (snr_db.float() / 10)))[:, None, None]
    if noise is None:
        noise = torch.randn_like(y)
    rx = (y / scale + sigma * noise) * scale * mask
    return rx, noise


def _modnet(sm_list, bm_list, sigmoid, x, cond_scalar, layer_num=7):
    """The official SwinJSCC modulation network with a per-sample scalar condition (B,)."""
    s = cond_scalar.float()[:, None]
    temp = None
    for i in range(layer_num):
        temp = sm_list[i](x.detach() if i == 0 else temp)
        temp = temp * bm_list[i](s).unsqueeze(1)
    return sigmoid(sm_list[-1](temp))


class Teacher(nn.Module):
    """ESG-SC teacher codec: encoder (1) and decoder (7) with nested channels and the modulation (21)."""

    def __init__(self, pretrained=OFFICIAL):
        super().__init__()
        self.enc = SwinJSCC_Encoder(**_enc_kwargs())
        self.dec = SwinJSCC_Decoder(**_dec_kwargs())
        if pretrained:
            sd = torch.load(pretrained, map_location="cpu")
            self.enc.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
            self.dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=True)
        self.film_e = PriorFiLM(4, D_LAT)
        self.film_d = PriorFiLM(4, D_LAT)
        self.res = None

    def set_resolution(self, H, W):
        if self.res != (H, W):
            self.enc.update_resolution(H, W)
            self.dec.update_resolution(H // PATCH, W // PATCH)
            self.res = (H, W)

    def encode(self, x, snr_db, cbar, prior, c):
        """x: (B, 3, H, W) in [0, 1]; snr_db, cbar: (B,); prior, c: (B, L). Returns the latent Y of (1), (B, L, C)."""
        self.set_resolution(x.shape[2], x.shape[3])
        e = self.enc
        t = e.patch_embed(x)
        for layer in e.layers:
            t = layer(t)
        t = e.norm(t)
        t = t * _modnet(e.sm_list1, e.bm_list1, e.sigmoid1, t, snr_db)         # SNR modulation network
        t = t * _modnet(e.sm_list, e.bm_list, e.sigmoid, t, cbar)              # rate modulation network (average rate)
        return self.film_e(t, cond_tokens(prior, c, snr_db, cbar))            # (21)

    def decode(self, rx, snr_db, cbar, prior, c):
        """Reconstruction (7) from the zero-filled received latent."""
        d = self.dec
        t = self.film_d(rx, cond_tokens(prior, c, snr_db, cbar))              # (21)
        t = t * _modnet(d.sm_list, d.bm_list, d.sigmoid, t, snr_db)
        for layer in d.layers:
            t = layer(t)
        B, L, N = t.shape
        return t.reshape(B, d.H, d.W, N).permute(0, 3, 1, 2)

    def forward(self, x, snr_db, cbar, prior, c, noise=None):
        y = self.encode(x, snr_db, cbar, prior, c)
        m = channel_mask(c)
        rx, noise = awgn(y, m, snr_db, noise)
        return self.decode(rx, snr_db, cbar, prior, c), y, m, noise


class _Swin(nn.Module):
    """Two Swin blocks (regular and shifted windows) at a given resolution."""

    def __init__(self, dim, heads, res, window=8):
        super().__init__()
        self.blocks = nn.ModuleList([SwinTransformerBlock(dim=dim, input_resolution=res, num_heads=heads, window_size=window,
                                                          shift_size=0 if i == 0 else window // 2) for i in range(2)])

    def set_resolution(self, res):
        for b in self.blocks:
            b.input_resolution = res
            b.update_mask()

    def forward(self, t):
        for b in self.blocks:
            t = b(t)
        return t


class _DW(nn.Module):
    """Depthwise separable residual block."""

    def __init__(self, ch):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        return x + self.pw(F.gelu(self.dw(x)))


class Student(nn.Module):
    """Lightweight UAV encoder f_e of Sec. III-D-3 (ESG-SC): two stride-2 convolutions with 32 and 64 channels to H/4,
    two depthwise separable residual blocks, a stride-2 convolution to H/8 x 128 with two Swin blocks, another to
    H/16 x 192 with two Swin blocks, and a linear projection to the N x C latent, followed by the modulation (21)."""

    def __init__(self, dims=(32, 64, 128, 192)):
        super().__init__()
        c0, c1, c2, c3 = dims
        self.stem = nn.Sequential(nn.Conv2d(3, c0, 3, 2, 1), nn.GELU(), nn.Conv2d(c0, c1, 3, 2, 1), nn.GELU(), _DW(c1), _DW(c1))
        self.down2 = nn.Conv2d(c1, c2, 2, 2)
        self.swin2 = _Swin(c2, 4, (32, 32))
        self.down3 = nn.Conv2d(c2, c3, 2, 2)
        self.swin3 = _Swin(c3, 6, (16, 16))
        self.norm = nn.LayerNorm(c3)
        self.head = nn.Linear(c3, D_LAT)
        self.cond = PriorFiLM(4, D_LAT)
        self.res = None

    def set_resolution(self, H, W):
        if self.res != (H, W):
            self.swin2.set_resolution((H // 8, W // 8))
            self.swin3.set_resolution((H // 16, W // 16))
            self.res = (H, W)

    def encode(self, x, snr_db, cbar, prior, c):
        B, _, H, W = x.shape
        self.set_resolution(H, W)
        f = self.down2(self.stem(x))
        t = self.swin2(f.flatten(2).transpose(1, 2))
        f = t.transpose(1, 2).reshape(B, -1, H // 8, W // 8)
        t = self.swin3(self.down3(f).flatten(2).transpose(1, 2))
        t = self.head(self.norm(t))
        return self.cond(t, cond_tokens(prior, c, snr_db, cbar))


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def encoder_flops(enc_fn, H=512, W=640, device="cuda"):
    """FLOPs of one encoder call at (H, W) with torch's flop counter (one multiply-accumulate = 2 FLOPs, Table IV)."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.rand(1, 3, H, W, device=device)
    L = (H // PATCH) * (W // PATCH)
    z = torch.zeros(1, L, device=device)
    s = torch.tensor([10.0], device=device)
    r = torch.tensor([96.0], device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        enc_fn(x, s, r, z, torch.full((1, L), 96.0, device=device))
    return fc.get_total_flops()
