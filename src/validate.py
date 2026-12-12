# Offline benchmark checks for the solver and fusion source terms. usage: python validate.py <out.json> [device] [N]
import sys, json, math, time
import numpy as np
import torch
from mhd import MHD, to_cons, to_prim, G
from physics import sigv_dt, p_brems, E_ALPHA, KEV

out = sys.argv[1]
dev = sys.argv[2] if len(sys.argv) > 2 else 'cpu'
N = int(sys.argv[3]) if len(sys.argv) > 3 else 256
dt_ = torch.float64
torch.set_grad_enabled(False)
res = {}

# A. Bosch-Hale <sigma v>_DT against the paper's table (Bosch & Hale 1992, Table VIII), cm^3/s
tab = {1: 6.857e-21, 2: 2.977e-19, 5: 1.366e-17, 10: 1.136e-16, 20: 4.330e-16, 50: 8.649e-16, 100: 8.544e-16}
res['bosch_hale'] = {str(k): dict(table=v, ours=float(sigv_dt(float(k))) * 1e6,
                                  rel_err=float(sigv_dt(float(k))) * 1e6 / v - 1) for k, v in tab.items()}

# B. ideal ignition temperature: alpha heating = bremsstrahlung (density independent)
def f(T):
    n = 1e30
    return 0.25 * n * n * float(sigv_dt(T)) * E_ALPHA - float(p_brems(torch.tensor(n, dtype=dt_), torch.tensor(T, dtype=dt_)))
lo, hi = 2.0, 10.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
res['ideal_ignition_keV'] = 0.5 * (lo + hi)


def totals(U, dx):
    a = dx * dx
    return dict(mass=float(U[0].sum()) * a, mx=float(U[1].sum()) * a, my=float(U[2].sum()) * a,
                Bx=float(U[3].sum()) * a, By=float(U[4].sum()) * a, E=float(U[5].sum()) * a)


def run(U, s, tend, D=None, cb=None):
    t, n = 0.0, 0
    while t < tend - 1e-12:
        cmax = float(s.max_speed(U))
        dt = min(s.cfl * s.dx / cmax, tend - t)
        if D is not None:
            dt = min(dt, 0.2 * s.dx ** 2 / float(D.max()))
        U = s.step(U, dt, cmax, D)
        t += dt; n += 1
        if cb: cb(U, t)
    return U, n


# C. Orszag-Tang vortex (periodic unit box, gamma 5/3), t = 0.5
t0 = time.time()
x = (torch.arange(N, dtype=dt_, device=dev) + 0.5) / N
Y, X = torch.meshgrid(x, x, indexing='ij')
B0 = 1 / math.sqrt(4 * math.pi)
W = torch.stack([torch.full_like(X, 25 / (36 * math.pi)), -torch.sin(2 * math.pi * Y), torch.sin(2 * math.pi * X),
                 -B0 * torch.sin(2 * math.pi * Y), B0 * torch.sin(4 * math.pi * X), torch.full_like(X, 5 / (12 * math.pi)),
                 torch.zeros_like(X)])
U = to_cons(W)
s = MHD(N, N, 1.0 / N, cfl=0.4)
c0 = totals(U, s.dx)
U, nst = run(U, s, 0.5)
c1 = totals(U, s.dx)
Wp = to_prim(U)
res['orszag_tang'] = dict(N=N, steps=nst, wall_s=time.time() - t0,
                          rel_change={k: (c1[k] - c0[k]) / (abs(c0[k]) if abs(c0[k]) > 1e-12 else 1.0) for k in c0},
                          divB_norm_max_mean=s.divb(U), p_max=float(Wp[5].max()), p_min=float(Wp[5].min()),
                          rho_max=float(Wp[0].max()), floor_E=float(s.floor_E), nan=int(torch.isnan(U).sum()))
np.save(out.replace('.json', '_ot_p.npy'), Wp[5].cpu().numpy())

# D. resistive diffusion of a sinusoidal field: B_y = b sin(kx) decays as exp(-D k^2 t); total energy conserved
M = 128
x = (torch.arange(M, dtype=dt_, device=dev) + 0.5) / M
Y, X = torch.meshgrid(x, x, indexing='ij')
k = 2 * math.pi
b = 1e-3
W = torch.stack([torch.ones_like(X), torch.zeros_like(X), torch.zeros_like(X), torch.zeros_like(X),
                 b * torch.sin(k * X), torch.full_like(X, 100.0), torch.zeros_like(X)])
U = to_cons(W)
s = MHD(M, M, 1.0 / M)
Dv = 2e-3
D = torch.full_like(X, Dv)
E0 = float(U[5].sum())
tend = 2.0
U, nst = run(U, s, tend, D)
amp = float((U[4] * torch.sin(k * X)).mean() * 2)
res['resistive_decay'] = dict(D=Dv, t=tend, amp_num=amp, amp_exact=b * math.exp(-Dv * k * k * tend),
                              rel_err=amp / (b * math.exp(-Dv * k * k * tend)) - 1,
                              energy_rel_change=float(U[5].sum()) / E0 - 1, steps=nst)

# E. GLM cleaning: Gaussian divergence error B_x = exp(-r^2/r0^2) in a static plasma, max |div B| vs time
W = torch.stack([torch.ones_like(X), torch.zeros_like(X), torch.zeros_like(X),
                 0.1 * torch.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / 0.05 ** 2), torch.zeros_like(X),
                 torch.full_like(X, 1.0), torch.zeros_like(X)])
U = to_cons(W)
s = MHD(M, M, 1.0 / M)
hist = [(0.0, s.divb(U)[0])]
marks = [0.1, 0.2, 0.4, 0.8]
def cb(U, t):
    if marks and t >= marks[0]:
        hist.append((t, s.divb(U)[0])); marks.pop(0)
run(U, s, 0.8, None, cb)
res['glm_cleaning'] = dict(t_divBnorm=hist, reduction=hist[-1][1] / hist[0][1])

json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
