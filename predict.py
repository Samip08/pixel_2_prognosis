#!/usr/bin/env python3
"""
Pixels to Prognosis, Round 2: trained weights -> tumour segmentation masks.

For every case folder in --input_dir (4 MRI modalities: t1n, t1c, t2w, t2f) this writes
<case_id>.nii.gz to --output_dir: same shape and affine as the input, integer labels
0 background, 1 necrotic/non-enhancing core, 2 edema, 3 enhancing tumour.

Example:
    python predict.py --input_dir test_inputs --weights weights/weights.pt \
                               --post weights/postproc.json --output_dir preds

Pipeline: crop to brain -> clip 0.5-99.5 percentile and z-score inside the brain (per modality)
-> 3D residual U-Net, sliding window (128^3, 50 % overlap, Gaussian weighting), flip TTA
-> per-region threshold + small-component removal -> nested labels -> paste back to full size.
No pretrained models are used; the weights were trained from scratch on the provided data only.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import nibabel as nib
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage

MODS = ['t1n', 't1c', 't2w', 't2f']
P = 128
WIDTHS = (24, 48, 96, 192, 320)
S26 = np.ones((3, 3, 3), bool)
FLIP_SETS = {1: [()], 4: [(), (1,), (2,), (3,)],
             8: [(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3)]}
# used only if no post-processing json is found next to the weights or passed with --post
DEFAULT_POST = dict(params=dict(WT=dict(th=0.4, cc=200), TC=dict(th=0.7, cc=200), ET=dict(th=0.5, cc=200)),
                    fill_holes=False, et_min_voxels=0)


# ---------------------------------------------------------------- model (identical to training)
class Blk(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.c1 = nn.Sequential(nn.Conv3d(i, o, 3, padding=1, bias=False), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01, True))
        s.c2 = nn.Sequential(nn.Conv3d(o, o, 3, padding=1, bias=False), nn.InstanceNorm3d(o, affine=True))
        s.sk = nn.Identity() if i == o else nn.Sequential(nn.Conv3d(i, o, 1, bias=False), nn.InstanceNorm3d(o, affine=True))
        s.act = nn.LeakyReLU(0.01, True)

    def forward(s, x): return s.act(s.c2(s.c1(x)) + s.sk(x))


class UNet3D(nn.Module):
    def __init__(s, cin=4, cout=3, f=WIDTHS):
        super().__init__()
        s.enc = nn.ModuleList(); c = cin
        for o in f: s.enc.append(Blk(c, o)); c = o
        s.pool = nn.MaxPool3d(2); s.up = nn.ModuleList(); s.dec = nn.ModuleList()
        for i in range(len(f) - 1, 0, -1):
            s.up.append(nn.ConvTranspose3d(f[i], f[i - 1], 2, stride=2)); s.dec.append(Blk(f[i - 1] * 2, f[i - 1]))
        s.out = nn.Conv3d(f[0], cout, 1)
        s.ds_q = nn.Conv3d(f[2], cout, 1)   # deep-supervision heads, only used in training
        s.ds_h = nn.Conv3d(f[1], cout, 1)

    def forward(s, x):
        sk = []; q = h = None
        for i, e in enumerate(s.enc):
            x = e(x)
            if i < len(s.enc) - 1: sk.append(x); x = s.pool(x)
        for j, (u, d) in enumerate(zip(s.up, s.dec)):
            x = d(torch.cat([u(x), sk.pop()], 1))
            if j == 1: q = s.ds_q(x)
            if j == 2: h = s.ds_h(x)
        out = s.out(x)
        return [out, h, q] if s.training else out


def load_model(path, dev):
    sd = torch.load(path, map_location=dev, weights_only=True)
    if 'ema' in sd and 'model' in sd: sd = sd['ema']          # a full training checkpoint (last.pt)
    net = UNet3D().to(dev); net.load_state_dict(sd); net.eval()
    return net


# ---------------------------------------------------------------- reading cases
def find_files(case_dir):
    """The four modality files of one case. A modality may be a file or a folder holding one file."""
    out = {}
    for m in MODS:
        c = sorted(f for f in glob.glob(os.path.join(case_dir, '*')) if m in os.path.basename(f))
        if not c: return None
        p = c[0]
        if os.path.isdir(p):
            fs = sorted(f for f in glob.glob(os.path.join(p, '**', '*'), recursive=True) if os.path.isfile(f))
            if not fs: return None
            p = fs[0]
        out[m] = p
    return out


def find_cases(input_dir):
    single = find_files(input_dir)                              # input_dir is itself one case
    if single: return {os.path.basename(os.path.normpath(input_dir)): single}
    cases = {}
    for d in sorted(os.listdir(input_dir)):
        full = os.path.join(input_dir, d)
        if not os.path.isdir(full): continue
        f = find_files(full)
        if f: cases[d] = f
        else: print(f'skipping {d}: one of {MODS} is missing')
    return cases


# ---------------------------------------------------------------- preprocessing (identical to training)
def preprocess(files):
    imgs = [nib.load(files[m]) for m in MODS]
    x = np.stack([im.get_fdata(dtype=np.float32) for im in imgs])
    brain = (x != 0).any(0)
    if not brain.any(): return None
    idx = np.argwhere(brain)
    lo = np.maximum(idx.min(0) - 4, 0); hi = np.minimum(idx.max(0) + 5, brain.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    x = x[(slice(None),) + sl]; bm = brain[sl]
    for c in range(4):
        a, b = np.percentile(x[c][bm], [0.5, 99.5]); xc = np.clip(x[c], a, b); v = xc[bm]
        x[c] = np.where(bm, (xc - v.mean()) / (v.std() + 1e-8), 0)
    return dict(x=x.astype(np.float16), lo=lo, hi=hi, shape=brain.shape, affine=imgs[0].affine)


# ---------------------------------------------------------------- network inference
def make_gw(dev):
    g = torch.exp(-((torch.arange(P, device=dev) - (P - 1) / 2) ** 2) / (2 * (P / 4) ** 2))
    return (g[:, None, None] * g[None, :, None] * g[None, None, :]).clamp_min(1e-3)


def starts(S):
    e = max(S - P, 0); s = list(range(0, e + 1, P // 2))
    if s[-1] != e: s.append(e)
    return s


@torch.no_grad()
def sliding(net, x, GW, dev):
    C, D, H, Wd = x.shape; pd = [max(0, P - q) for q in (D, H, Wd)]
    xp = F.pad(x.float(), (0, pd[2], 0, pd[1], 0, pd[0])); _, D2, H2, W2 = xp.shape
    out = torch.zeros(3, D2, H2, W2, device=dev); cnt = torch.zeros(1, D2, H2, W2, device=dev)
    for a in starts(D2):
        for b in starts(H2):
            for c in starts(W2):
                with torch.autocast('cuda', dtype=torch.float16, enabled=(dev != 'cpu')):
                    o = net(xp[None, :, a:a + P, b:b + P, c:c + P])
                out[:, a:a + P, b:b + P, c:c + P] += torch.sigmoid(o.float())[0] * GW
                cnt[:, a:a + P, b:b + P, c:c + P] += GW
    return (out / cnt)[:, :D, :H, :Wd]


@torch.no_grad()
def predict_probs(net, x16, flips, GW, dev):
    """Mean sigmoid probability of (WT, TC, ET) over the flip-TTA views, zero outside the brain."""
    x = torch.from_numpy(x16).to(dev).float()
    brain = (x != 0).any(0)
    p = 0
    for f in flips:
        q = sliding(net, torch.flip(x, f) if f else x, GW, dev)
        p = p + (torch.flip(q, f) if f else q)
    return (p / len(flips) * brain).cpu().numpy()


# ---------------------------------------------------------------- post-processing (identical to the validation sweep)
def remove_small_cc(m, k):
    if k <= 0 or not m.any(): return m
    lbl, n = ndimage.label(m, S26)
    cnt = np.bincount(lbl.ravel()); keep = cnt >= k; keep[0] = False
    return keep[lbl]


def regions_from_prob(p, prm, fill=False, vmin=0):
    et = remove_small_cc(p[2] > prm['ET']['th'], prm['ET']['cc'])
    tc = remove_small_cc(p[1] > prm['TC']['th'], prm['TC']['cc']) | et
    if fill: tc = ndimage.binary_fill_holes(tc)
    wt = remove_small_cc(p[0] > prm['WT']['th'], prm['WT']['cc']) | tc
    if et.sum() < vmin: et = np.zeros_like(et)              # these voxels stay in TC, so they become label 1
    return wt, tc, et


def to_full_label(wt, tc, et, lo, hi, shape):
    lab = np.zeros(wt.shape, np.uint8); lab[wt] = 2; lab[tc] = 1; lab[et] = 3
    full = np.zeros(shape, np.uint8); full[tuple(slice(a, b) for a, b in zip(lo, hi))] = lab
    return full


def load_post(path, weights):
    if path is None:
        c = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(weights)), '*postproc*.json')))
        path = c[0] if c else None
    if path is None:
        print('WARNING: no post-processing json found, using the built-in defaults'); return DEFAULT_POST
    j = json.load(open(path))
    print('post-processing settings from', path)
    return dict(params=j['params'], fill_holes=bool(j.get('fill_holes', False)), et_min_voxels=int(j.get('et_min_voxels', 0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input_dir', required=True, help='folder with one sub-folder per case (or a single case folder)')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--weights', required=True, help='weights.pt')
    ap.add_argument('--post', default=None, help='postproc.json (default: any *postproc*.json next to the weights)')
    ap.add_argument('--tta', type=int, default=8, choices=[1, 4, 8], help='number of flip views (default 8)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0, help='only the first N cases (for a quick test)')
    a = ap.parse_args()

    dev = a.device; post = load_post(a.post, a.weights)
    cases = find_cases(a.input_dir)
    if a.limit: cases = dict(list(cases.items())[:a.limit])
    if not cases: sys.exit('no cases found in ' + a.input_dir)
    os.makedirs(a.output_dir, exist_ok=True)
    torch.manual_seed(42); torch.backends.cudnn.benchmark = True
    net = load_model(a.weights, dev); GW = make_gw(dev); flips = FLIP_SETS[a.tta]
    print(f'{len(cases)} cases, device {dev}, {len(flips)} TTA views, post {post}')

    t0 = time.time()
    for i, (cid, files) in enumerate(cases.items(), 1):
        t = time.time(); pre = preprocess(files)
        if pre is None:                                                  # empty scan: nothing to segment
            shape = nib.load(files[MODS[0]]).shape; affine = nib.load(files[MODS[0]]).affine
            full = np.zeros(shape, np.uint8)
        else:
            p = predict_probs(net, pre['x'], flips, GW, dev)
            wt, tc, et = regions_from_prob(p, post['params'], post['fill_holes'], post['et_min_voxels'])
            full = to_full_label(wt, tc, et, pre['lo'], pre['hi'], pre['shape']); affine = pre['affine']
        nib.save(nib.Nifti1Image(full, affine), os.path.join(a.output_dir, f'{cid}.nii.gz'))
        print(f'[{i}/{len(cases)}] {cid} {time.time() - t:.1f}s  voxels WT {int((full > 0).sum())} TC {int(((full == 1) | (full == 3)).sum())} ET {int((full == 3).sum())}')
    print(f'done: {len(cases)} cases in {(time.time() - t0) / 60:.1f} min -> {a.output_dir}')


if __name__ == '__main__':
    main()
