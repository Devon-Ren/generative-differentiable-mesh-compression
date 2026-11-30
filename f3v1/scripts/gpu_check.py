"""gpu_check.py (f3v1): 10-second check that torch + the compiled nvdiffrast kernels run on THIS GPU model, at the
resolutions the experiments use (incl. > 2048 and not divisible by 8). Exit code 2 and a FAILED line on any problem."""
import sys, time
import torch
t0 = time.time()
if not torch.cuda.is_available():
    print('FAILED gpu_check: CUDA not available (not on a GPU node?)'); sys.exit(2)
cap = torch.cuda.get_device_capability(0)
print(f'[gpu] {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}  {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB'
      f'  torch {torch.__version__}  torch built for {torch.cuda.get_arch_list()}', flush=True)
try:
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext(device='cuda')
    pos = torch.tensor([[[-0.8, -0.8, 0.5, 1], [0.8, -0.8, 0.5, 1], [0, 0.8, 0.5, 1]]], dtype=torch.float32, device='cuda', requires_grad=True)
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device='cuda')
    col = torch.rand(1, 3, 3, device='cuda', requires_grad=True)
    for H, W in [(960, 1280), (1920, 2560), (4152, 6228)]:
        rast, _ = dr.rasterize(ctx, pos, tri, resolution=[H, W])
        img, _ = dr.interpolate(col, rast, tri)
        img = dr.antialias(img, rast, pos, tri)
        img.mean().backward()
        cov = float((rast[..., 3] > 0).float().mean())
        if not (0.28 < cov < 0.36): raise RuntimeError(f'coverage {cov:.3f} at {W}x{H}, expected 0.32 (rasterizer output wrong)')
        if not (torch.isfinite(pos.grad).all() and float(col.grad.abs().sum()) > 0): raise RuntimeError(f'bad gradients at {W}x{H}')
        print(f'[gpu] nvdiffrast rasterize + interpolate + antialias + backward OK at {W}x{H} (coverage {cov:.3f})', flush=True)
except Exception as e:
    msg = f'{type(e).__name__}: {e}'
    print(f'FAILED gpu_check: {msg[:600]}')
    if 'no kernel image' in msg:
        print('  -> nvdiffrast was compiled for a different GPU architecture. Rebuild it with TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0".')
    sys.exit(2)
print(f'GPU CHECK OK ({time.time() - t0:.0f}s)')
