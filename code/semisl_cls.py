"""
semisl_cls.py - Wave 2-B and Wave 3 Track C: semi-supervised classification on Crop36 (FashionLetters36 object
crops, 36 classes).

Labeled split = the crops of the labeled IMAGES of ~/SSL_Wave2/roots/<ratio>/.../labeled.txt (same image-level
split as the detection runs); unlabeled = all 26,716 train crops, labels never read (USB convention: the
unlabeled set includes the labeled images). Test = the 6,699 Crop36 test crops.

Methods (Microsoft USB classic_cv defaults): SGD lr 0.03, momentum 0.9, nesterov, wd 5e-4 (not on BN / bias),
cosine lr * cos(7 pi k / 16 K), labeled batch 64, EMA 0.999 model evaluated, fp32.
  supervised   labeled CE only (weak aug)
  pseudolabel  + CE on argmax of the model's own weak-view prediction if max prob >= 0.95; uratio 1;
               weight ramps linearly to 1 over the first 40 % of steps
  meanteacher  + MSE(softmax(student(weak view 2)), softmax(EMA teacher(weak view 1))) x 50, uratio 1, same ramp
               [Unified] two independent weak views as in the paper (USB feeds a strong view)
  fixmatch     + CE(strong view, argmax(weak view)) where max prob >= 0.95; uratio 7
               [Unified] the weak unlabeled view goes through its own no-grad forward (BN batch statistics are
               not shared with the labeled / strong batch) so that 64 + 448 + 448 images fit in 8 GB
  flexmatch    fixmatch with class-wise thresholds 0.95 * M(beta_c), M(x) = x / (2 - x), with threshold warm-up
Wave 3 (Track C) adds, with the same data / model / optimiser / EMA / evaluation:
  pimodel      MSE(softmax(f(weak view 2)), softmax(f(weak view 1)).detach()) x 10, same ramp, uratio 1
               [Unified] two weak views as in the paper (USB feeds a strong view), as meanteacher above
  vat          KL(p(x) || p(x + r_adv)), one power iteration, xi 1e-6, eps 6 (on the 3 x 96 x 96 input in 0..1),
               x 1 with the ramp, + entropy minimisation x 0.06, uratio 1
  uda          CE(strong, softmax(weak / 0.4)) where max softmax(weak) >= 0.8, uratio 7, TSA none
               [Unified] target sharpened with T 0.4 as in the paper (USB's hook returns it unsharpened)
  mixmatch     K = 2 weak views, average + sharpen T 0.5, MixUp alpha 0.5 over [labeled, u1, u2],
               labeled soft CE + 100 x ramp x MSE, uratio 1   [Unified] two weak views as in the paper
  remixmatch   distribution alignment to the labeled class distribution, sharpen T 0.5, 2 strong views, MixUp
               alpha 0.75, soft CE x 1.5 + anchoring CE x 0.5 (ramp over 1/64) + rotation loss x 0.5, uratio 1
  freematch    self-adaptive threshold time_p x p_model(c) / max p_model (EMA 0.999), fairness x 0.001, uratio 7
  softmatch    uniform distribution alignment + truncated-Gaussian weight (n_sigma 2, EMA 0.999), uratio 7
  The unlabeled forwards of pimodel / vat / mixmatch / remixmatch keep the BN running statistics unchanged
  (USB bn_controller). uda / freematch / softmatch use the fixmatch layout above.
Augmentation on the GPU. weak: random translation +-12.5 % (no flip: letters are not mirror-invariant).
strong: weak + RandAugment (2 of: identity, autocontrast, brightness, contrast, sharpness, posterize, solarize,
rotate, shear x / y, translate x / y; random magnitude; equalize omitted) + Cutout (side up to 0.5, gray fill).
Input like the rest of Wave 1: grayscale x / 255 repeated to 3 channels, no mean / std.

    python semisl_cls.py --method fixmatch --ratio p10 --init scratch --tag cls_p10_fixmatch_scratch
    python semisl_cls.py --method fixmatch --ratio p10 --init ~/SSL_Wave1b/runs/ssl_vicreg/backbone_e200.pth \
        --tag cls_p10_fixmatch_vicreg200
    python semisl_cls.py --method fixmatch --ratio p01 --init scratch --tag smoke --smoke     # CPU-friendly check
Writes <--out>/runs/<tag>/result.json and <--out>/logs/<tag>.log (last line "DONE <tag>"); --out defaults to
~/SSL_Wave2, Wave 3 runs use --out ~/SSL_Wave3. Since Wave 3 result.json also holds the online (non-EMA) top-1
and the per-evaluation diagnostics (mask, accuracy of the pseudo-labels against the true labels - read for this
log only, never for training).
"""
import argparse
import contextlib
import copy
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

HOME = Path.home()
DATA = HOME / "SSL_Wave1" / "datasets" / "ssl"
FL36 = HOME / "SSL_Wave1" / "datasets" / "FashionLetters36"
ROOTS = HOME / "SSL_Wave2" / "roots"
OUT = HOME / "SSL_Wave2"
CLASSES = ("tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle_boot",
           *[chr(ord("A") + i) for i in range(26)])


# ------------------------------------------------------------------------------------------------ data
def load_data(ratio, device, max_test=None):
    tr, te = np.load(DATA / "crop36_train.npz"), np.load(DATA / "crop36_test.npz")
    ids = [x for x in (FL36 / "ImageSets/Main/trainval.txt").read_text().split() if x]
    cls_id = {c.lower(): i for i, c in enumerate(CLASSES)}
    img_of_crop, names = [], []
    for k, i in enumerate(ids):                      # same order as prep_ssl_data.py
        for o in ET.parse(FL36 / "Annotations" / f"{i}.xml").getroot().iter("object"):
            img_of_crop.append(k)
            names.append(cls_id[o.find("name").text.strip().lower()])
    img_of_crop = np.array(img_of_crop)
    if len(names) != len(tr["y"]) or not np.array_equal(np.array(names), tr["y"]):
        raise SystemExit("crop order does not match crop36_train.npz - rebuild with prep_ssl_data.py")
    if ratio == "p100":
        lab_mask = np.ones(len(names), bool)
    else:
        lab_ids = set((ROOTS / ratio / "datasets/FashionLetters36/ImageSets/Main/labeled.txt").read_text().split())
        lab_imgs = np.array([i in lab_ids for i in ids])
        lab_mask = lab_imgs[img_of_crop]
    xt, yt = te["x"], te["y"]
    if max_test:
        xt, yt = xt[:max_test], yt[:max_test]
    g = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)     # noqa: E731
    return dict(x=g(tr["x"]), y=g(tr["y"]), lab=g(np.nonzero(lab_mask)[0]), xt=g(xt), yt=yt,
                n_lab_imgs=int(len(set(img_of_crop[lab_mask]))), n_lab=int(lab_mask.sum()))


def to_float(xu8):                         # uint8 [B,H,W] -> float [B,1,H,W] in 0..1
    return xu8.float().div_(255.0).unsqueeze(1)


def to_input(x):                           # [B,1,H,W] -> [B,3,H,W]
    return x.expand(-1, 3, -1, -1)


# ------------------------------------------------------------------------------------------------ GPU aug
def affine(x, rot=None, shx=None, shy=None, tx=None, ty=None, fill=0.0):
    b = x.shape[0]
    z = torch.zeros(b, device=x.device)
    rot = z if rot is None else rot
    shx = z if shx is None else shx
    shy = z if shy is None else shy
    tx = z if tx is None else tx
    ty = z if ty is None else ty
    c, s = torch.cos(rot), torch.sin(rot)
    a = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)          # rotation
    sh = torch.stack([torch.stack([torch.ones_like(z), shx], -1), torch.stack([shy, torch.ones_like(z)], -1)], -2)
    m = torch.cat([a @ sh, torch.stack([tx, ty], -1).unsqueeze(-1) * 2], -1)            # translate in [-1,1] units
    grid = F.affine_grid(m, x.shape, align_corners=False)
    out = F.grid_sample(x - fill, grid, align_corners=False, padding_mode="zeros") + fill
    return out


def weak(x):
    b = x.shape[0]
    t = lambda: (torch.rand(b, device=x.device) * 2 - 1) * 0.125     # noqa: E731
    return affine(x, tx=t(), ty=t())


def _u(b, lo, hi, dev):
    return torch.rand(b, device=dev) * (hi - lo) + lo


def _sign(b, dev):
    return torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)


def strong(x):
    x = weak(x)
    b, dev = x.shape[0], x.device
    n_ops = 12
    ops = torch.randint(0, n_ops, (b, 2), device=dev)
    v = lambda t: t.view(b, 1, 1, 1)                                    # noqa: E731
    for j in range(1, n_ops):                                          # 0 = identity
        m = ((ops[:, 0] == j) | (ops[:, 1] == j))
        if not m.any():
            continue
        if j == 1:                                                     # autocontrast
            lo = x.amin(dim=(1, 2, 3), keepdim=True)
            hi = x.amax(dim=(1, 2, 3), keepdim=True)
            y = (x - lo) / (hi - lo).clamp_min(1e-3)
        elif j == 2:                                                   # brightness factor 0.05-0.95
            y = x * v(_u(b, 0.05, 0.95, dev))
        elif j == 3:                                                   # contrast
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            y = mean + (x - mean) * v(_u(b, 0.05, 0.95, dev))
        elif j == 4:                                                   # sharpness (blend with 3x3 smooth)
            k = torch.tensor([[1., 1., 1.], [1., 5., 1.], [1., 1., 1.]], device=dev).view(1, 1, 3, 3) / 13
            blur = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k)
            y = blur + (x - blur) * v(_u(b, 0.05, 0.95, dev))
        elif j == 5:                                                   # posterize 4-8 bits
            bits = torch.randint(4, 9, (b,), device=dev).float()
            q = v(2.0 ** (8 - bits))
            y = torch.floor(x * 255 / q) * q / 255
        elif j == 6:                                                   # solarize
            th = v(torch.rand(b, device=dev))
            y = torch.where(x >= th, 1 - x, x)
        elif j == 7:                                                   # rotate +-30 deg
            y = affine(x, rot=_u(b, 0, 30, dev) * _sign(b, dev) * math.pi / 180)
        elif j == 8:
            y = affine(x, shx=_u(b, 0, 0.3, dev) * _sign(b, dev))
        elif j == 9:
            y = affine(x, shy=_u(b, 0, 0.3, dev) * _sign(b, dev))
        elif j == 10:
            y = affine(x, tx=_u(b, 0, 0.3, dev) * _sign(b, dev))
        else:                                                          # 11: translate y
            y = affine(x, ty=_u(b, 0, 0.3, dev) * _sign(b, dev))
        x = torch.where(v(m), y.clamp(0, 1), x)
    # cutout: square side U(0, 0.5) * size, gray fill
    h = x.shape[-1]
    side = (torch.rand(b, device=dev) * 0.5 * h).long()
    cy, cx = torch.randint(0, h, (b,), device=dev), torch.randint(0, h, (b,), device=dev)
    ar = torch.arange(h, device=dev)
    my = ((ar.view(1, h) - cy.view(b, 1)).abs() <= side.view(b, 1) // 2)
    mx = ((ar.view(1, h) - cx.view(b, 1)).abs() <= side.view(b, 1) // 2)
    cut = (my.unsqueeze(2) & mx.unsqueeze(1)).unsqueeze(1) & (side.view(b, 1, 1, 1) > 0)
    return torch.where(cut, torch.full_like(x, 0.5), x)


# ------------------------------------------------------------------------------------------------ model / optim
def make_model(init, device):
    m = torchvision.models.resnet18(weights=None)
    m.fc = nn.Identity()
    if init != "scratch":
        m.load_state_dict(torch.load(Path(init).expanduser(), map_location="cpu", weights_only=True))   # strict
    m.fc = nn.Linear(512, len(CLASSES))
    return m.to(device)


def make_optimizer(model, lr, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)                 # BN weights / biases: no wd
    return torch.optim.SGD([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
                           lr=lr, momentum=0.9, nesterov=True)


@torch.no_grad()
def ema_update(ema, model, m):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(m).add_(p.detach(), alpha=1 - m)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


@torch.no_grad()
def evaluate(model, d, bs=1024):
    from sklearn.metrics import f1_score
    model.eval()
    pred = torch.cat([model(to_input(to_float(d["xt"][k:k + bs]))).argmax(1).cpu()
                      for k in range(0, len(d["xt"]), bs)]).numpy()
    model.train()
    return float((pred == d["yt"]).mean()), float(f1_score(d["yt"], pred, average="macro"))


# ------------------------------------------------------------------------------------------------ Wave 3 helpers
@contextlib.contextmanager
def bn_frozen(model):
    """USB bn_controller: forward in train mode (batch statistics) but keep the running statistics unchanged."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    with torch.no_grad():
        saved = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bns]
    try:
        yield
    finally:                                  # .data assignment as USB: no in-place op on tensors saved for backward
        for m, (rm, rv, nb) in zip(bns, saved):
            m.running_mean.data = rm
            m.running_var.data = rv
            m.num_batches_tracked.data = nb


def forward_feat(m, x):
    """torchvision ResNet-18 forward that also returns the 512-d pooled feature."""
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
    f = torch.flatten(m.avgpool(x), 1)
    return f, m.fc(f)


def soft_ce(logits, target):                                  # USB ce_loss with a soft target, per sample
    return torch.sum(-target * F.log_softmax(logits, dim=-1), dim=1)


def mse_consistency(logits, target_prob):                     # USB consistency_loss 'mse', mean
    return F.mse_loss(torch.softmax(logits, dim=-1), target_prob, reduction="none").mean(dim=1).mean()


def sharpen(p, t):
    p = p ** (1.0 / t)
    return p / p.sum(dim=-1, keepdim=True)


def l2_normalize(d):
    return d / (d.flatten(1).norm(dim=1).view(-1, *([1] * (d.ndim - 1))) + 1e-16)


def kl_div_with_logit(q_logit, p_logit):                      # USB VAT: KL(q || p), mean over the batch
    q = F.softmax(q_logit, dim=1)
    return ((q * F.log_softmax(q_logit, dim=1)).sum(1) - (q * F.log_softmax(p_logit, dim=1)).sum(1)).mean()


def entropy(logits):
    return -(F.softmax(logits, 1) * F.log_softmax(logits, 1)).sum(1).mean()


def vat_lds(f, x, ul_y, xi=1e-6, eps=6.0):
    """Local distributional smoothness with one power iteration (USB vat_loss, vat_embed False)."""
    d = (xi * l2_normalize(torch.randn_like(x))).requires_grad_(True)
    g, = torch.autograd.grad(kl_div_with_logit(ul_y.detach(), f(x + d)), d)
    r_adv = eps * l2_normalize(g.detach())
    return kl_div_with_logit(ul_y.detach(), f(x + r_adv)), r_adv


def mixup_one_target(x, y, alpha, is_bias=True):              # USB mixup_one_target
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    if is_bias:
        lam = max(lam, 1 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], lam * y + (1 - lam) * y[idx], lam


def rotate4(x, rv):
    out = x.clone()
    for k in range(1, 4):
        sel = rv == k
        if sel.any():
            out[sel] = torch.rot90(x[sel], k, dims=(2, 3))
    return out


class DistAlignEMA:                                           # USB DistAlignEMAHook (p_target fixed)
    def __init__(self, p_target, m=0.999):
        self.p_target, self.m, self.p_model = p_target, m, None

    @torch.no_grad()
    def __call__(self, probs):
        mean = probs.mean(0)
        self.p_model = mean if self.p_model is None else self.p_model * self.m + mean * (1 - self.m)
        a = probs * (self.p_target + 1e-6) / (self.p_model + 1e-6)
        return a / a.sum(dim=-1, keepdim=True)


class FreeMatchSAT:                                           # USB FreeMatchThresholingHook (no quantile, no clip)
    def __init__(self, nc, device, m=0.999):
        self.m = m
        self.p_model = torch.ones(nc, device=device) / nc
        self.label_hist = torch.ones(nc, device=device) / nc
        self.time_p = self.p_model.mean()

    @torch.no_grad()
    def mask(self, probs):
        max_p, idx = probs.max(dim=-1)
        self.time_p = self.time_p * self.m + (1 - self.m) * max_p.mean()
        self.p_model = self.p_model * self.m + (1 - self.m) * probs.mean(dim=0)
        hist = torch.bincount(idx, minlength=self.p_model.shape[0]).to(self.p_model.dtype)
        self.label_hist = self.label_hist * self.m + (1 - self.m) * (hist / hist.sum())
        mod = self.p_model / self.p_model.max()
        return max_p.ge(self.time_p * mod[idx]).to(max_p.dtype)


def _inf_to_zero(t):
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def freematch_fairness(mask, logits_s, p_model, label_hist):  # USB freematch.entropy_loss (same sign)
    logits_s = logits_s[mask.bool()]
    prob_s = logits_s.softmax(dim=-1)
    hist_s = torch.bincount(prob_s.argmax(-1), minlength=logits_s.shape[1]).to(logits_s.dtype)
    hist_s = hist_s / hist_s.sum()
    mod_p = p_model.reshape(1, -1) * _inf_to_zero(1 / label_hist.reshape(1, -1)).detach()
    mod_p = mod_p / mod_p.sum(dim=-1, keepdim=True)
    mod_s = prob_s.mean(dim=0, keepdim=True) * _inf_to_zero(1 / hist_s).detach()
    mod_s = mod_s / mod_s.sum(dim=-1, keepdim=True)
    return (mod_p * torch.log(mod_s + 1e-12)).sum(dim=1).mean()


class SoftMatchWeight:                                        # USB SoftMatchWeightingHook (per_class False)
    def __init__(self, nc, device, m=0.999, n_sigma=2):
        self.m, self.n_sigma = m, n_sigma
        self.mu = torch.tensor(1.0 / nc, device=device)
        self.var = torch.tensor(1.0, device=device)

    @torch.no_grad()
    def mask(self, probs):
        max_p = probs.max(dim=-1).values
        self.mu = self.m * self.mu + (1 - self.m) * max_p.mean()
        self.var = self.m * self.var + (1 - self.m) * max_p.var(unbiased=True)
        return torch.exp(-((torch.clamp(max_p - self.mu, max=0.0) ** 2) / (2 * self.var / (self.n_sigma ** 2))))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["supervised", "pseudolabel", "meanteacher", "fixmatch",
                                                         "flexmatch", "pimodel", "vat", "uda", "mixmatch",
                                                         "remixmatch", "freematch", "softmatch"])
    ap.add_argument("--ratio", required=True, choices=["p01", "p05", "p10", "p25", "p100"])
    ap.add_argument("--init", default="scratch", help="scratch or an SSL backbone .pth (torchvision keys)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="5 steps, batch 8, 512 test crops (works on CPU)")
    ap.add_argument("--out", default=str(OUT), help="output root (runs/, logs/); Wave 3: ~/SSL_Wave3")
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.batch_size, a.eval_every = 5, 8, 0
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = Path(a.out).expanduser()
    run_dir, log_path = out / "runs" / a.tag, out / "logs" / f"{a.tag}.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    d = load_data(a.ratio, device, max_test=512 if a.smoke else None)
    uratio = {"supervised": 0, "pseudolabel": 1, "meanteacher": 1, "fixmatch": 7, "flexmatch": 7, "pimodel": 1,
              "vat": 1, "uda": 7, "mixmatch": 1, "remixmatch": 1, "freematch": 7, "softmatch": 7}[a.method]
    B, BU, tau = a.batch_size, a.batch_size * uratio, 0.95
    model = make_model(a.init, device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad = False
    opt = make_optimizer(model, 0.03, 5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: max(0.0, math.cos(7 * math.pi * k / (16 * a.steps))))
    n_u = len(d["y"])
    selected = torch.full((n_u,), -1, dtype=torch.long, device=device)      # FlexMatch learning status
    NC = len(CLASSES)                                                       # Wave 3 state below
    rot_head = None
    if a.method == "remixmatch":             # rotation head, same optimiser groups (wd on the matrix only)
        rot_head = nn.Linear(512, 4).to(device)
        opt.param_groups[0]["params"].append(rot_head.weight)
        opt.param_groups[1]["params"].append(rot_head.bias)
    lb_dist = torch.bincount(d["y"][d["lab"]], minlength=NC).float()
    da_remix = DistAlignEMA(lb_dist / lb_dist.sum())
    da_soft = DistAlignEMA(torch.ones(NC, device=device) / NC)
    sat, smw = FreeMatchSAT(NC, device), SoftMatchWeight(NC, device)
    diags = []
    log(f"start {a.tag}: method {a.method}, ratio {a.ratio} ({d['n_lab_imgs']} labeled images, {d['n_lab']} labeled "
        f"crops, {n_u} unlabeled crops), init {a.init}, steps {a.steps}, batch {B} + {BU} unlabeled, device {device}")
    if a.smoke:                       # visual check: rows = original, weak, strong (8 labeled crops)
        import torchvision.utils as vu
        xs = to_float(d["x"][d["lab"][:8]])
        vu.save_image(torch.cat([xs, weak(xs), strong(xs)]), run_dir / "aug_check.png", nrow=8)
        log(f"augmentation sample written to {run_dir / 'aug_check.png'}")
    t0, curve = time.time(), []
    model.train()
    for step in range(a.steps):
        li = d["lab"][torch.randint(0, len(d["lab"]), (B,), device=device)]
        xl, yl = to_float(d["x"][li]), d["y"][li]
        ramp = min(1.0, step / (0.4 * a.steps))
        stats = {}
        if a.method == "supervised":
            loss = F.cross_entropy(model(to_input(weak(xl))), yl)
        else:
            ui = torch.randint(0, n_u, (BU,), device=device)
            xu = to_float(d["x"][ui])
            if a.method in ("fixmatch", "flexmatch"):
                with torch.no_grad():                                          # pseudo-labels only
                    lw = model(to_input(weak(xu)))
                logits = model(to_input(torch.cat([weak(xl), strong(xu)])))
                ll, ls = logits[:B], logits[B:]
                probs = torch.softmax(lw, 1)
                conf, pseudo = probs.max(1)
                if a.method == "fixmatch":
                    mask = (conf >= tau).float()
                else:
                    cnt = torch.bincount(selected[selected >= 0], minlength=len(CLASSES)).float()
                    unused = (selected < 0).sum().float()
                    denom = torch.maximum(cnt.max(), unused).clamp_min(1.0)   # threshold warm-up
                    beta = cnt / denom
                    mask = (conf >= tau * (beta[pseudo] / (2.0 - beta[pseudo]))).float()
                    over = conf >= tau
                    selected[ui[over]] = pseudo[over]
                lu = (F.cross_entropy(ls, pseudo, reduction="none") * mask).mean()
                loss = F.cross_entropy(ll, yl) + lu
                stats = {"mask": float(mask.mean())}
            elif a.method == "pseudolabel":
                logits = model(to_input(torch.cat([weak(xl), weak(xu)])))
                ll, lu_ = logits[:B], logits[B:]
                conf, pseudo = torch.softmax(lu_.detach(), 1).max(1)
                mask = (conf >= tau).float()
                lu = (F.cross_entropy(lu_, pseudo, reduction="none") * mask).mean()
                loss = F.cross_entropy(ll, yl) + ramp * lu
                stats = {"mask": float(mask.mean())}
            elif a.method == "meanteacher":                                    # meanteacher
                with torch.no_grad():
                    ema.train()
                    target = torch.softmax(ema(to_input(weak(xu))), 1)
                logits = model(to_input(torch.cat([weak(xl), weak(xu)])))
                ll, lu_ = logits[:B], logits[B:]
                lu = F.mse_loss(torch.softmax(lu_, 1), target, reduction="none").mean(1).mean()
                loss = F.cross_entropy(ll, yl) + 50.0 * ramp * lu
            # ---------------------------------------------------------------- Wave 3 methods (yu: diagnostics only)
            elif a.method in ("uda", "freematch", "softmatch"):           # FixMatch layout (8 GB)
                yu = d["y"][ui]
                with torch.no_grad():
                    lw = model(to_input(weak(xu)))
                logits = model(to_input(torch.cat([weak(xl), strong(xu)])))
                ll, ls = logits[:B], logits[B:]
                probs = torch.softmax(lw, 1)
                conf, pseudo = probs.max(1)
                if a.method == "uda":
                    mask = (conf >= 0.8).float()
                    lu = (soft_ce(ls, torch.softmax(lw / 0.4, 1)) * mask).mean()
                elif a.method == "freematch":
                    mask = sat.mask(probs)
                    lu = (F.cross_entropy(ls, pseudo, reduction="none") * mask).mean()
                    if mask.sum() > 0:
                        lu = lu + 0.001 * freematch_fairness(mask, ls, sat.p_model, sat.label_hist)
                    stats["time_p"] = float(sat.time_p)
                else:
                    mask = smw.mask(da_soft(probs))
                    lu = (F.cross_entropy(ls, pseudo, reduction="none") * mask).mean()
                    stats["mu"] = float(smw.mu)
                loss = F.cross_entropy(ll, yl) + lu
                stats.update(mask=float(mask.mean()), pseudo_acc=float((pseudo == yu).float().mean()))
            elif a.method == "pimodel":
                yu = d["y"][ui]
                ll = model(to_input(weak(xl)))
                with bn_frozen(model):
                    with torch.no_grad():
                        lw = model(to_input(weak(xu)))
                    l2 = model(to_input(weak(xu)))
                lu = mse_consistency(l2, torch.softmax(lw, 1))
                loss = F.cross_entropy(ll, yl) + 10.0 * ramp * lu
                stats["pseudo_acc"] = float((lw.argmax(1) == yu).float().mean())
            elif a.method == "vat":
                yu = d["y"][ui]
                ll = model(to_input(weak(xl)))
                xin = to_input(weak(xu)).contiguous()
                with bn_frozen(model):
                    ul_y = model(xin)
                    lu, r_adv = vat_lds(model, xin, ul_y)
                loss = F.cross_entropy(ll, yl) + 1.0 * ramp * lu + 0.06 * entropy(ul_y)
                stats.update(pseudo_acc=float((ul_y.detach().argmax(1) == yu).float().mean()),
                             r_adv_px=float(r_adv.abs().mean()))
            elif a.method == "mixmatch":
                yu = d["y"][ui]
                w1, w2 = weak(xu), weak(xu)
                with torch.no_grad(), bn_frozen(model):
                    q = sharpen((torch.softmax(model(to_input(w1)), 1) + torch.softmax(model(to_input(w2)), 1)) / 2,
                                0.5)
                mx, my, lam = mixup_one_target(torch.cat([weak(xl), w1, w2]),
                                               torch.cat([F.one_hot(yl, NC).float(), q, q]), 0.5)
                chunks = list(torch.split(mx, B))
                lgs = [model(to_input(chunks[0]))]
                with bn_frozen(model):
                    lgs += [model(to_input(c)) for c in chunks[1:]]
                lu = mse_consistency(torch.cat(lgs[1:]), my[B:])
                loss = soft_ce(lgs[0], my[:B]).mean() + 100.0 * ramp * lu
                stats.update(pseudo_acc=float((q.argmax(1) == yu).float().mean()), lam=lam)
            else:                                                              # remixmatch
                yu = d["y"][ui]
                ramp_r = min(1.0, step / ((1 / 64) * a.steps))
                xw = weak(xu)
                with torch.no_grad(), bn_frozen(model):
                    q = sharpen(da_remix(torch.softmax(model(to_input(xw)), 1)), 0.5)
                s0, s1 = strong(xu), strong(xu)
                with bn_frozen(model):
                    u1_logits = model(to_input(s0))
                mx, my, lam = mixup_one_target(torch.cat([weak(xl), s0, s1, xw]),
                                               torch.cat([F.one_hot(yl, NC).float(), q, q, q]), 0.75)
                chunks = list(torch.split(mx, B))
                lgs = [model(to_input(chunks[0]))]
                with bn_frozen(model):
                    lgs += [model(to_input(c)) for c in chunks[1:]]
                lu = soft_ce(torch.cat(lgs[1:]), my[B:]).mean()
                u1 = soft_ce(u1_logits, q).mean()
                rv = torch.randint(0, 4, (BU,), device=device)
                with bn_frozen(model):
                    feat, _ = forward_feat(model, to_input(rotate4(s0, rv)))
                rot = F.cross_entropy(rot_head(feat), rv)
                loss = soft_ce(lgs[0], my[:B]).mean() + 0.5 * ramp_r * u1 + 1.5 * ramp_r * lu + 0.5 * rot
                stats.update(pseudo_acc=float((q.argmax(1) == yu).float().mean()), rot=float(rot), u1=float(u1))
        if not torch.isfinite(loss):
            log(f"FAILED non-finite loss at step {step}")
            raise SystemExit(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema_update(ema, model, 0.999)
        if a.eval_every and (step + 1) % a.eval_every == 0:
            t1, f1 = evaluate(ema, d)
            curve.append({"step": step + 1, "top1": t1, "macro_f1": f1})
            diags.append({"step": step + 1, **{k: round(float(v), 4) for k, v in stats.items()}})
            extra = " ".join(f"{k} {v:.3f}" for k, v in stats.items())
            log(f"step {step + 1}/{a.steps} loss {loss.item():.4f} {extra} lr {sched.get_last_lr()[0]:.4f} "
                f"EMA test top1 {t1:.4f} macro F1 {f1:.4f} ({(time.time() - t0) / 60:.1f} min)")
    t1, f1 = evaluate(ema, d)
    o1, of1 = evaluate(model, d)                # online model (Wave 3): short runs are judged on it
    if stats:
        diags.append({"step": a.steps, **{k: round(float(v), 4) for k, v in stats.items()}})
    res = {"tag": a.tag, "method": a.method, "ratio": a.ratio, "init": a.init, "steps": a.steps,
           "labeled_images": d["n_lab_imgs"], "labeled_crops": d["n_lab"], "ema_top1": t1, "ema_macro_f1": f1,
           "minutes": round((time.time() - t0) / 60, 1), "curve": curve, "online_top1": o1, "online_macro_f1": of1,
           "seed": a.seed, "diag": diags}
    (run_dir / "result.json").write_text(json.dumps(res, indent=1))
    log(f"final EMA test top1 {t1:.4f} macro F1 {f1:.4f} | online top1 {o1:.4f} macro F1 {of1:.4f}")
    log(f"DONE {a.tag}")


if __name__ == "__main__":
    main()
