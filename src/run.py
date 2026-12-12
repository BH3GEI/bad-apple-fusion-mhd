# Bad Apple!! as the spatial drive pattern of a magnetised D-T plasma: 2D resistive MHD + Bosch-Hale fusion,
# alpha self-heating, bremsstrahlung, end losses. Renders 1440x1080 segments + per-frame telemetry.
# usage: python run.py --start 3393 --end 3843 --warm 150 --out out/spike
import argparse, os, json, zlib, math, subprocess, time
import numpy as np
import torch
import torch.nn.functional as F
from mhd import MHD, to_cons, to_prim
from physics import Units, Sources, sigv_dt, E_ALPHA, E_NEUT, KEV

ap = argparse.ArgumentParser()
ap.add_argument('--mask', default='mask1024.bin.z')
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=6570)
ap.add_argument('--warm', type=int, default=0)
ap.add_argument('--gw', type=int, default=1024)
ap.add_argument('--gh', type=int, default=768)
ap.add_argument('--Lx', type=float, default=6.4, help='box width, mm')
ap.add_argument('--n0', type=float, default=3e30)
ap.add_argument('--Tc', type=float, default=0.1, help='cold fuel / wall temperature, keV')
ap.add_argument('--dtf', type=float, default=0.004, help='physical time per video frame, code units (t0)')
ap.add_argument('--tauE', type=float, default=2.0, help='end energy-loss time, frames')
ap.add_argument('--tauN', type=float, default=15.0, help='refuelling / momentum exchange time, frames')
ap.add_argument('--Tdrive', type=float, default=6.5, help='drive strength as the T reached at n0 without fusion, keV')
ap.add_argument('--B0', type=float, default=1.0, help='initial field amplitude, code units')
ap.add_argument('--sig_alpha', type=float, default=0.15, help='alpha deposition kernel sigma, mm')
ap.add_argument('--cfl', type=float, default=0.4)
ap.add_argument('--seg', type=int, default=150)
ap.add_argument('--out', default='out/run')
ap.add_argument('--crf', type=int, default=15)
ap.add_argument('--rw', type=int, default=1440)
ap.add_argument('--rh', type=int, default=1080)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--fp64', action='store_true')
args = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DT = torch.float64 if args.fp64 else torch.float32
torch.set_grad_enabled(False)
os.makedirs(args.out, exist_ok=True)
GW, GH = args.gw, args.gh
dx = args.Lx / GW
u = Units(args.n0, 1e-3)
tauE, tauN = args.tauE * args.dtf, args.tauN * args.dtf
q0 = 3 * (args.Tdrive - args.Tc) / tauE
DMAX = 0.15 * dx * dx / (0.4 * dx / 10.0)       # keeps the explicit resistive step within the CFL step for c ~ 10
src = Sources(u, GH, GW, dx, dev, q0, args.Tc, tauE, tauN, args.sig_alpha, DMAX, DT)
sol = MHD(GH, GW, dx, cfl=args.cfl)

# ---- masks: packed bits (1 = black = driven), smoothed by ~1 cell
raw = np.frombuffer(zlib.decompress(open(args.mask, 'rb').read()), np.uint8).reshape(6570, args.gh, args.gw // 8)
gk = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06], device=dev, dtype=DT)


def mask(f):
    m = torch.from_numpy(np.unpackbits(raw[min(max(f, 0), 6569)], axis=-1).astype(np.float32)).to(dev, DT)
    m = F.conv2d(F.pad(m[None, None], (2, 2, 0, 0), mode='circular'), gk.view(1, 1, 1, 5))
    m = F.conv2d(F.pad(m, (0, 0, 2, 2), mode='circular'), gk.view(1, 1, 5, 1))
    return m[0, 0]


# ---- grid, initial state
ys = (torch.arange(GH, device=dev, dtype=DT) + 0.5) * dx
xs = (torch.arange(GW, device=dev, dtype=DT) + 0.5) * dx
Y, X = torch.meshgrid(ys, xs, indexing='ij')
Lx, Ly = GW * dx, GH * dx


def initial():
    bx = args.B0 * torch.sin(2 * math.pi * 2 * Y / Ly)
    by = 0.6 * args.B0 * torch.sin(2 * math.pi * 3 * X / Lx + 0.7)
    W = torch.stack([torch.ones_like(X), torch.zeros_like(X), torch.zeros_like(X), bx, by,
                     2 * args.Tc * torch.ones_like(X), torch.zeros_like(X)])
    return to_cons(W)


# ---- spectral helpers (flux function for field lines)
ky = torch.fft.fftfreq(GH, d=dx, device=dev, dtype=torch.float64) * 2 * math.pi
kx = torch.fft.rfftfreq(GW, d=dx, device=dev, dtype=torch.float64) * 2 * math.pi
K2 = (ky[:, None] ** 2 + kx[None, :] ** 2)
K2[0, 0] = 1.0


def flux_fn(U):
    bxh = torch.fft.rfft2(U[3].double()); byh = torch.fft.rfft2(U[4].double())
    jh = 1j * kx[None, :] * byh - 1j * ky[:, None] * bxh
    ah = jh / K2
    ah[0, 0] = 0
    return torch.fft.irfft2(ah, s=(GH, GW)).to(DT)


# ---- palette: log10 T from 0.25 keV to 50 keV
STOPS = [(0.00, 3, 2, 9), (0.10, 20, 5, 28), (0.25, 92, 14, 82), (0.40, 196, 46, 146), (0.52, 242, 108, 196),
         (0.64, 156, 122, 255), (0.76, 92, 166, 255), (0.88, 192, 226, 255), (1.00, 255, 255, 255)]
T_LO, T_HI = 0.25, 50.0


def make_lut(n=1024):
    xs_ = np.linspace(0, 1, n)
    lut = np.zeros((n, 3))
    for c in range(3):
        lut[:, c] = np.interp(xs_, [s[0] for s in STOPS], [s[c + 1] for s in STOPS])
    return torch.tensor(lut / 255.0, device=dev, dtype=torch.float32)


LUT = make_lut()
RW, RH = args.rw, args.rh


def up(f):
    return F.interpolate(f[None, None].float(), size=(RH, RW), mode='bicubic', align_corners=False)[0, 0]


def render(U, T, Pf):
    Tl = torch.nan_to_num(torch.clamp(torch.log10(torch.clamp(up(T), min=1e-4) / T_LO) / math.log10(T_HI / T_LO), 0, 1), nan=0.0)
    rgb = LUT[(Tl * (LUT.shape[0] - 1)).long()]                       # (RH, RW, 3)
    # fusion glow: blurred fusion power density, additive blue-white
    g = up(src.blur(Pf) if src.kern is not None else Pf)
    g = torch.clamp(g / (q0 * 2.0), 0, 1) ** 0.7
    rgb = rgb + g[..., None] * torch.tensor([0.25, 0.35, 0.45], device=dev)
    # field lines: contours of the flux function A_z, constant on-screen width
    A = up(flux_fn(U))
    Bm = torch.sqrt(up(U[3]) ** 2 + up(U[4]) ** 2)
    dA = 0.045 * args.B0 * Ly / 2
    ph = A / dA
    d = (ph - torch.round(ph)).abs() * dA / (Bm + 1e-6) * (RW / Lx)   # distance to nearest line in pixels
    line = torch.clamp(1.2 - d / 0.9, 0, 1) * torch.clamp(Bm / args.B0, 0, 1.5) / 1.5
    cold = 1 - Tl
    rgb = rgb + (line * (0.15 + 0.32 * cold))[..., None] * torch.tensor([0.85, 0.80, 1.0], device=dev)
    return (torch.clamp(rgb, 0, 1) * 255 + 0.5).to(torch.uint8)


# ---- run
ckp = os.path.join(args.out, 'ckpt.pt')
f_first = args.start - args.warm
U = initial()
t_code = 0.0
f = f_first
tele = []
if args.resume and os.path.exists(ckp):
    c = torch.load(ckp, map_location=dev)
    U, t_code, f = c['U'].to(DT), c['t'], c['f']
    for k in src.budget: src.budget[k] = c['budget'][k].to(dev)
    src.mass_refuel = c['mref'].to(dev)
    sol.floor_E, sol.floor_M = c['fE'].to(dev), c['fM'].to(dev)
    tele = c['tele']
    print('resumed at frame', f)

mass0 = json.load(open(os.path.join(args.out, 'init.json')))['mass0'] if args.resume else float(U[0].sum().double()) * dx * dx
E00 = json.load(open(os.path.join(args.out, 'init.json')))['E0'] if args.resume else float(U[5].sum().double()) * dx * dx
if not args.resume:
    json.dump(dict(mass0=mass0, E0=E00, args=vars(args), units=u.describe(), q0=q0, tauE=tauE, tauN=tauN, dx_mm=dx,
                   DMAX=DMAX), open(os.path.join(args.out, 'init.json'), 'w'), indent=1)

enc = None
seg_id = None
nsteps_tot = 0
wall0 = time.time()
m_cur = mask(f)
while f < args.end:
    m_next = mask(f + 1)
    # integrate one video frame with the drive linearly interpolated between frame f and f+1
    t_end = t_code + args.dtf
    nsub = 0
    while t_code < t_end - 1e-12:
        cmax = float(sol.max_speed(U))
        dt = min(args.cfl * dx / cmax, t_end - t_code)
        s = (t_code + 0.5 * dt - (t_end - args.dtf)) / args.dtf
        W = to_prim(U)
        T = W[5] / (2 * W[0])
        D = src.diffusivity(T)
        dt = min(dt, 0.2 * dx * dx / DMAX)
        U = sol.step(U, dt, cmax, D)
        U, (Pa, Pn, Pb, T) = src.apply(U, dt, (1 - s) * m_cur + s * m_next)
        t_code += dt
        nsub += 1
    nsteps_tot += nsub
    f += 1
    m_cur = m_next
    if f - 1 < args.start:
        continue
    fr = f - 1
    # ---- telemetry for frame fr
    W = to_prim(U)
    T = W[5] / (2 * W[0])
    a = dx * dx
    nan = int(torch.isnan(U).sum())
    Pf = Pa * (1 + E_NEUT / E_ALPHA)
    Bmag = torch.sqrt(W[3] ** 2 + W[4] ** 2)
    dbm, dbmean = sol.divb(U)
    Etot = float(U[5].sum().double()) * a
    bud = {k: float(v) for k, v in src.budget.items()}
    Esrc = bud['drive'] + bud['alpha'] + bud['brems'] + bud['endloss'] + bud['refuel'] + float(sol.floor_E)
    mass = float(U[0].sum().double()) * a
    depth = 1.0   # per mm of depth
    rec = dict(f=fr, t_ps=t_code * u.t0 * 1e12, nsub=nsub, nan=nan,
               Tmax_keV=float(T.max()), Tmax_1e8K=float(T.max()) * 1.160451812e7 / 1e8,
               Tmean_driven_keV=float((T * m_cur).sum() / (m_cur.sum() + 1e-9)),
               rho_max=float(W[0].max()), rho_min=float(W[0].min()),
               Bmax_T=float(Bmag.max()) * u.B0, divB_norm_max=dbm, divB_norm_mean=dbmean,
               Pfus_W_per_m=float(Pf.sum()) * a * u.P0 * 1e-6,
               Pfus_peak_W_m3=float(Pf.max()) * u.P0,
               Pdrive_W_per_m=float(q0 * m_cur.sum()) * a * u.P0 * 1e-6,
               mass_budget_err=(mass - mass0 - float(src.mass_refuel) - float(sol.floor_M)) / mass0,
               energy_budget_err=(Etot - E00 - Esrc) / max(abs(E00), 1e-30),
               mass_rel=mass / mass0, budget=bud, floorE=float(sol.floor_E))
    rec['Q'] = rec['Pfus_W_per_m'] / max(rec['Pdrive_W_per_m'], 1e-30)
    tele.append(rec)
    if fr % 10 == 0 or fr == args.end - 1:
        el = time.time() - wall0
        print(f"f {fr} sub {nsub} Tmax {rec['Tmax_keV']:.2f} keV ({rec['Tmax_1e8K']:.2f}e8 K) rho {rec['rho_min']:.3f}-{rec['rho_max']:.2f} "
              f"B {rec['Bmax_T']/1e3:.1f} kT divB {dbm:.2e} Pfus {rec['Pfus_W_per_m']:.3g} W/m Q {rec['Q']:.2f} "
              f"Eerr {rec['energy_budget_err']:.1e} Merr {rec['mass_budget_err']:.1e} nan {nan} wall {el:.0f}s", flush=True)
    # ---- render
    img = render(U, T, Pf).cpu().numpy()
    sid = (fr - args.start) // args.seg
    if sid != seg_id:
        if enc:
            enc.stdin.close(); enc.wait()
        seg_id = sid
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{RW}x{RH}',
                                '-r', '30', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(args.crf),
                                '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                                '-color_trc', 'bt709', os.path.join(args.out, f'seg_{fr:04d}.mp4')], stdin=subprocess.PIPE)
    enc.stdin.write(img.tobytes())
    if (fr + 1 - args.start) % args.seg == 0 or fr == args.end - 1:
        enc.stdin.close(); enc.wait(); enc = None; seg_id = None
        torch.save(dict(U=U.cpu(), t=t_code, f=f, budget={k: v.cpu() for k, v in src.budget.items()}, mref=src.mass_refuel.cpu(),
                        fE=torch.as_tensor(sol.floor_E).cpu(), fM=torch.as_tensor(sol.floor_M).cpu(), tele=tele), ckp + '.tmp')
        os.replace(ckp + '.tmp', ckp)
        json.dump(tele, open(os.path.join(args.out, 'telemetry.json'), 'w'))
if enc:
    enc.stdin.close(); enc.wait()
json.dump(tele, open(os.path.join(args.out, 'telemetry.json'), 'w'))
print('DONE', nsteps_tot, time.time() - wall0)
