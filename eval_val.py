#!/usr/bin/env python3
"""
Recompute per-case validation scores (Dice, HD95, lesion counts) for the final weights.

Uses the same preprocessing, sliding-window inference and post-processing as predict.py,
on the 46 validation cases listed in logs/split.json, and compares with the expert masks.

Example (Kaggle, T4):
    python eval_val.py --train_dir /kaggle/input/.../train --split logs/split.json \
        --weights weights/weights.pt --post weights/postproc.json --out per_case_val.csv
"""
import argparse, glob, json, os, time
import numpy as np, nibabel as nib, pandas as pd, torch
from scipy import ndimage
import predict as P   # predict.py must be in the same folder

S26 = np.ones((3, 3, 3), bool)
PEN, MIN_LESION = 100.0, 50


def metrics(p, g):
    """dice, hd95 (mm), lesion-wise dice, false lesions, missed lesions"""
    u = p | g
    if not u.any(): return (1.0, 0.0, 1.0, 0, 0)
    box = ndimage.find_objects(u.astype(np.uint8))[0]
    sl = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in box)
    p, g = p[sl], g[sl]
    dice = 2.0 * (p & g).sum() / (p.sum() + g.sum())
    if p.any() and g.any():
        ps = p & ~ndimage.binary_erosion(p); gs = g & ~ndimage.binary_erosion(g)
        d1 = ndimage.distance_transform_edt(~ps)[gs]; d2 = ndimage.distance_transform_edt(~gs)[ps]
        hd = float(min(PEN, max(np.percentile(d1, 95), np.percentile(d2, 95))))
    else: hd = PEN
    zone, ng = ndimage.label(ndimage.binary_dilation(g, S26, iterations=3), S26) if g.any() else (None, 0)
    pl, npred = ndimage.label(p, S26)
    used, scores, missed = set(), [], 0
    for i in range(1, ng + 1):
        z = zone == i; gi = z & g
        ids = np.unique(pl[z]); ids = ids[ids > 0]
        used.update(ids.tolist())
        if gi.sum() < MIN_LESION: continue
        pm = np.isin(pl, ids)
        scores.append(2.0 * (pm & gi).sum() / (pm.sum() + gi.sum()))
        missed += int(len(ids) == 0)
    fp = npred - len(used)
    lw = float(sum(scores) / (len(scores) + fp)) if len(scores) + fp else 1.0
    return (float(dice), hd, lw, fp, missed)


def find_seg(case_dir):
    c = sorted(f for f in glob.glob(os.path.join(case_dir, '*')) if 'seg' in os.path.basename(f))
    if not c: raise FileNotFoundError(f'no seg file in {case_dir}')
    p = c[0]
    if os.path.isdir(p):
        p = sorted(f for f in glob.glob(os.path.join(p, '**', '*'), recursive=True) if os.path.isfile(f))[0]
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train_dir', required=True, help='competition train folder (one sub-folder per case, with seg)')
    ap.add_argument('--split', required=True, help='logs/split.json')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--post', required=True)
    ap.add_argument('--out', default='per_case_val.csv')
    ap.add_argument('--tta', type=int, default=8, choices=[1, 4, 8])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    val_ids = json.load(open(a.split))['val']
    if a.limit: val_ids = val_ids[:a.limit]
    post = P.load_post(a.post, a.weights)
    net = P.load_model(a.weights, a.device); GW = P.make_gw(a.device); flips = P.FLIP_SETS[a.tta]
    rows, t0 = [], time.time()
    for i, cid in enumerate(val_ids, 1):
        files = P.find_files(os.path.join(a.train_dir, cid))
        pre = P.preprocess(files)
        prob = P.predict_probs(net, pre['x'], flips, GW, a.device)
        regs = P.regions_from_prob(prob, post['params'], post['fill_holes'], post['et_min_voxels'])
        sl = tuple(slice(lo, hi) for lo, hi in zip(pre['lo'], pre['hi']))
        y = np.asarray(nib.load(find_seg(os.path.join(a.train_dir, cid))).dataobj).astype(np.uint8)[sl]
        gts = [y > 0, (y == 1) | (y == 3), y == 3]
        row = dict(case=cid)
        for n, m, g in zip(['WT', 'TC', 'ET'], regs, gts):
            d, h, lw, fp, fn = metrics(m, g)
            row.update({f'{n}_dice': round(d, 4), f'{n}_hd95': round(h, 2), f'{n}_false_lesions': fp,
                        f'{n}_missed': fn, f'{n}_gt_vox': int(g.sum()), f'{n}_pred_vox': int(m.sum())})
        rows.append(row)
        print(f'[{i}/{len(val_ids)}] {cid} dice WT {row["WT_dice"]} TC {row["TC_dice"]} ET {row["ET_dice"]}  ({time.time() - t0:.0f}s)')
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print('\nmean over cases:'); print(df[[f'{n}_{m}' for m in ('dice', 'hd95') for n in ('WT', 'TC', 'ET')]].mean().round(4).to_string())
    print('\n8 lowest ET Dice:'); print(df.sort_values('ET_dice').head(8).to_string(index=False))


if __name__ == '__main__':
    main()
