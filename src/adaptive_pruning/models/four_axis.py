"""Four-axis profile family — resolution as a METHOD, not an observation (2026-07-15).

Extends the profile-scaling contribution (one checkpoint, balanced <-> power_save) with
the fourth axis's measured operating modes, behind the same one-knob API. Zero new
parameters, zero model changes: everything composes at inference time around the
multires-trained checkpoint (job 2190), whose forward adapts patch grid + pos-embed
natively to any input resolution (modtp_vit.py:1028-1045).

Modes (evidence base):
  power_save_extreme : enter at 160; escalate unconfident images to 224
                       (S2d, job 2192: real savings at tiny accuracy cost)
  power_save         : internal mechanisms @224, power_save profile   (canonical)
  balanced           : internal mechanisms @224, balanced profile     (canonical)
  accuracy_max       : 192+224 softmax-mean ensemble
                       (S2g/2196: +0.22pp over fixed-224 full-n, McNemar p=0.015)

Honest notes baked into the design:
  - Per-image escalation adaptivity is exact at batch_size=1 (routing is batch-averaged
    internally, modtp_vit.py:1205); at larger batches the escalation DECISION is still
    per-image (confidence is per-image) but the internal routing of each pass is
    batch-mean — same caveat as every Fusion number.
  - accuracy_max costs both passes (1.73x tokens); power_save_extreme pays the 160 pass
    on every image plus 224 on the escalated share. No hidden free lunch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FOUR_AXIS_MODES = {
    # NOTE: extreme uses the BALANCED internal profile at 160 — that is the exact
    # configuration S2d (escalation math) and S2i (1.615 GFLOPs @160) measured.
    # power_save@160 would save more but is an unmeasured combination; ship measured points.
    # Profile keys MUST be the seq_* entries: set_device_mode('balanced') would select the
    # legacy PARALLEL-era profile and silently shift the operating point (job 2200 lesson).
    'power_save_extreme': {'profile': 'seq_balanced', 'entry_res': 160,
                           'escalate_res': 224, 'escalate_threshold': 0.60},
    'power_save':         {'profile': 'seq_power_save', 'entry_res': 224},
    'balanced':           {'profile': 'seq_balanced', 'entry_res': 224},
    'accuracy_max':       {'profile': 'seq_balanced', 'ensemble_views': (192, 224)},
}


class FourAxisFusion(nn.Module):
    """Inference wrapper giving a loaded Fusion model the four-axis mode dial.

    model : a loaded MoDTP_ViT (multires checkpoint recommended; the 160-entry and
            ensemble modes rely on the resolution robustness trained in S2c).
    """

    def __init__(self, model, mode='balanced'):
        super().__init__()
        self.model = model
        self.mode = None
        self.last_pass_counts = None       # {res: n_images} of the latest forward
        self.set_mode(mode)

    def set_mode(self, mode):
        if mode not in FOUR_AXIS_MODES:
            raise ValueError(f'unknown mode {mode!r}; choose from {list(FOUR_AXIS_MODES)}')
        cfg = FOUR_AXIS_MODES[mode]
        if hasattr(self.model, 'set_device_mode'):
            self.model.set_device_mode(cfg['profile'])
        self.mode = mode
        return self

    def _pass(self, x, res):
        if res != x.shape[-1]:
            x = F.interpolate(x, size=(res, res), mode='bicubic',
                              align_corners=False, antialias=True)
        out = self.model(x)
        logits = out[0] if isinstance(out, tuple) else out
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits

    @torch.no_grad()
    def forward(self, x):
        cfg = FOUR_AXIS_MODES[self.mode]

        if 'ensemble_views' in cfg:                       # accuracy_max
            views = cfg['ensemble_views']
            probs = torch.stack([torch.softmax(self._pass(x, r).float(), -1)
                                 for r in views]).mean(0)
            self.last_pass_counts = {r: x.shape[0] for r in views}
            return torch.log(probs.clamp_min(1e-9))      # log-probs: argmax/CE-compatible

        entry = cfg['entry_res']
        logits = self._pass(x, entry)
        self.last_pass_counts = {entry: x.shape[0]}

        esc_res = cfg.get('escalate_res')
        if esc_res is not None:
            conf = torch.softmax(logits.float(), -1).max(-1).values
            need = conf < cfg['escalate_threshold']
            self.last_pass_counts[esc_res] = int(need.sum().item())
            if bool(need.any()):
                logits = logits.clone()
                logits[need] = self._pass(x[need], esc_res).to(logits.dtype)
        return logits
