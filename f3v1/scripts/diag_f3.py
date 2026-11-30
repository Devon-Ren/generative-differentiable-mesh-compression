"""diag_f3.py (f3v1): why did the optimisation not improve geometry? No training. Reads <run>/surface_init.npz and
surface_final.npz, reports (a) how far vertices moved, (b) depth-error anatomy before/after with one evaluator:
near-miss (5-20 %) vs gross (> 20 %), surface in front of / behind the truth, at depth edges vs interior.
usage: python scripts/diag_f3.py --data <synthetic dataset> --run <out dir of run_f3>"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from f3 import cams, carve
from scipy.ndimage import maximum_filter, minimum_filter

def anatomy(d, g, sky_thresh):
    """d rendered z-depth, g GT z-depth (0 = sky). returns dict of pixel fractions."""
    gg = np.where(g > 0, g, 1e6)
    edge = maximum_filter(gg, 5) / minimum_filter(gg, 5) > 1.1          # within 2 px of a depth discontinuity
    surf = g > 0
    rel = np.abs(d - g) / np.maximum(d, 1e-6)
    near = surf & (rel > 0.05) & (rel <= 0.20); gross = surf & (rel > 0.20)
    front = surf & (rel > 0.05) & (d < g); behind = surf & (rel > 0.05) & (d > g)
    skybad = (~surf) & (d < sky_thresh)
    bad = near | gross | skybad
    n = d.size
    return dict(bad=bad.sum() / n, near=near.sum() / n, gross=gross.sum() / n, front=front.sum() / n, behind=behind.sum() / n,
                sky_bad=skybad.sum() / n, edge_px=edge.sum() / n, bad_on_edge=(bad & edge).sum() / n, bad_interior=(bad & ~edge).sum() / n,
                bad_rate_edge=(bad & edge).sum() / max(edge.sum(), 1), bad_rate_interior=(bad & ~edge).sum() / max((~edge).sum(), 1))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--run', required=True)
    ap.add_argument('--grid', type=int, default=400); ap.add_argument('--ss', type=int, default=4)
    a = ap.parse_args()
    import torch
    from f3.render import Renderer
    views, gtd, meta = cams.load_synth(a.data)
    tr = [v for v in views if v.split == 'train']
    zi = np.load(os.path.join(a.run, 'surface_init.npz')); zf = np.load(os.path.join(a.run, 'surface_final.npz'))
    Vi, F, lid = zi['V'].astype(np.float64), zi['F'].astype(np.int64), zi['lid']; Vf = zf['V'].astype(np.float64)
    assert Vi.shape == Vf.shape and np.array_equal(F, zf['F'].astype(np.int64)), 'init/final surfaces do not match'
    lo, hi = carve.scene_box(tr, list(gtd['train'])); vox = float((hi - lo).max() / a.grid); diag = float(np.linalg.norm(hi - lo))
    near_, far_ = 1e-3 * diag, 200 * diag
    print(f'== diag_f3  run {a.run}  V {len(Vi)} F {len(F)}  vox {vox:.4f} m  lid {int(lid.sum())}')
    mv = np.linalg.norm(Vf - Vi, axis=1)[~lid]
    print(f'[A] vertex displacement (non-lid), in voxels: median {np.median(mv) / vox:.3f}  mean {mv.mean() / vox:.3f}  p90 {np.percentile(mv, 90) / vox:.3f}'
          f'  p99 {np.percentile(mv, 99) / vox:.3f}  max {mv.max() / vox:.2f} | moved > 0.1 vox: {np.mean(mv > 0.1 * vox) * 100:.1f}%  > 0.5 vox: {np.mean(mv > 0.5 * vox) * 100:.1f}%')
    print(f'    in metres: median {np.median(mv) * 1000:.1f} mm  p90 {np.percentile(mv, 90) * 1000:.1f} mm  (snap misses can be up to ~1 voxel = {vox * 1000:.0f} mm)')
    R = Renderer(torch.tensor(F), near_, far_, 'cuda'); z3 = torch.zeros(len(Vi), 3, device='cuda')
    keys = ['bad', 'near', 'gross', 'front', 'behind', 'sky_bad', 'edge_px', 'bad_on_edge', 'bad_interior', 'bad_rate_edge', 'bad_rate_interior']
    for sp in ('test', 'off'):
        vs = [v for v in views if v.split == sp]; G = gtd[sp]
        print(f'[B] {sp} ({len(vs)} views), % of pixels:')
        print('    ' + ' ' * 6 + ''.join(f'{k:>18s}' for k in keys))
        for name, V in (('init', Vi), ('final', Vf)):
            Xt = torch.tensor(V, dtype=torch.float32, device='cuda'); rows = []
            with torch.no_grad():
                for i, v in enumerate(vs):
                    d = R.render(Xt, z3, None, v, ss=a.ss, depth=True)['depth'].cpu().numpy()
                    rows.append(anatomy(d, G[i], far_ * 0.25))
            print(f'    {name:6s}' + ''.join(f'{np.mean([r[k] for r in rows]) * 100:18.2f}' for k in keys))
    print('reading: near = 5-20 % depth error (vertex placement), gross = > 20 % (missing / extra structure); front = surface closer than truth'
          ' (un-carved solid), behind = farther (thin structure missing); bad_rate_edge/interior = error rate within 2 px of a depth edge vs elsewhere')
    print('== DIAG DONE')
