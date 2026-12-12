# 2D compressible resistive MHD (planar: in-plane u, B; gamma = 5/3), finite volume on a periodic box.
# HLL Riemann solver + MUSCL (MC limiter, primitive variables) + SSP-RK2, Dedner GLM divergence cleaning
# (mixed hyperbolic/parabolic psi, conservative form), resistive E_z = D(T) J_z added as face fluxes so that
# mass, momentum, B and total energy are conserved to round-off by the transport step.
# Conserved U = [rho, mx, my, Bx, By, E, psi], code units: rho/rho0, u/u0, p/p0, B/sqrt(mu0 p0).
import math
import torch

G = 5.0 / 3.0
NV = 7


def to_prim(U):
    r = U[0]
    u = U[1] / r
    v = U[2] / r
    bx, by = U[3], U[4]
    p = (G - 1) * (U[5] - 0.5 * r * (u * u + v * v) - 0.5 * (bx * bx + by * by))
    return torch.stack([r, u, v, bx, by, p, U[6]])


def to_cons(W):
    r, u, v, bx, by, p, ps = W
    E = p / (G - 1) + 0.5 * r * (u * u + v * v) + 0.5 * (bx * bx + by * by)
    return torch.stack([r, r * u, r * v, bx, by, E, ps])


def _mc(W, dim):
    dl = W - torch.roll(W, 1, dim)
    dr = torch.roll(W, -1, dim) - W
    s = torch.minimum(torch.minimum(2 * dl.abs(), 2 * dr.abs()), 0.5 * (dl + dr).abs())
    return torch.where(dl * dr > 0, torch.sign(dl) * s, torch.zeros_like(s))


def _cf(r, p, bx, by):
    a2 = G * p / r
    b2 = (bx * bx + by * by) / r
    s = a2 + b2
    return torch.sqrt(0.5 * (s + torch.sqrt(torch.clamp(s * s - 4 * a2 * bx * bx / r, min=0))))


def hll_x(WL, WR, ch):
    """x-face flux (normal = component 1/3). Returns flux stack in conserved ordering."""
    rL, uL, vL, bxL, byL, pL, psL = WL
    rR, uR, vR, bxR, byR, pR, psR = WR
    bxs = 0.5 * (bxL + bxR) - 0.5 * (psR - psL) / ch
    pss = 0.5 * (psL + psR) - 0.5 * ch * (bxR - bxL)

    def side(r, u, v, by, p):
        b2 = bxs * bxs + by * by
        pt = p + 0.5 * b2
        E = p / (G - 1) + 0.5 * r * (u * u + v * v) + 0.5 * b2
        U = torch.stack([r, r * u, r * v, by, E])
        F = torch.stack([r * u, r * u * u + pt - bxs * bxs, r * u * v - bxs * by, u * by - v * bxs,
                         (E + pt) * u - bxs * (u * bxs + v * by)])
        return U, F, _cf(r, p, bxs, by)

    UL, FL, cL = side(rL, uL, vL, byL, pL)
    UR, FR, cR = side(rR, uR, vR, byR, pR)
    SL = torch.clamp(torch.minimum(uL - cL, uR - cR), max=0)
    SR = torch.clamp(torch.maximum(uL + cL, uR + cR), min=0)
    Fh = (SR * FL - SL * FR + SL * SR * (UR - UL)) / (SR - SL + 1e-30)
    return torch.stack([Fh[0], Fh[1], Fh[2], pss, Fh[3], Fh[4], ch * ch * bxs])


_SWAP = [0, 2, 1, 4, 3, 5, 6]   # x<->y component swap (rho, my, mx, By, Bx, E/p, psi)


class MHD:
    def __init__(self, H, W, dx, cfl=0.4, glm_alpha=0.4, pfloor=1e-4, rfloor=1e-3):
        self.H, self.W, self.dx = H, W, dx
        self.cfl, self.ga, self.pf, self.rf = cfl, glm_alpha, pfloor, rfloor
        self.floor_E = 0.0          # energy injected by floors (budget term)
        self.floor_M = 0.0

    def max_speed(self, U):
        W = to_prim(U)
        c = _cf(W[0], W[5], torch.sqrt(W[3] ** 2 + W[4] ** 2), torch.zeros_like(W[0]))  # isotropic fast speed bound
        return torch.max(torch.maximum(W[1].abs(), W[2].abs()) + c)

    def rhs(self, U, ch, D):
        """-div F for the transport step (ideal + GLM + resistive). D: magnetic diffusivity per cell (code units)."""
        dx = self.dx
        W = to_prim(U)
        # x direction (dim -1)
        sx = _mc(W, -1)
        WL = W + 0.5 * sx
        WR = torch.roll(W - 0.5 * sx, -1, -1)
        Fx = hll_x(WL, WR, ch)
        # y direction (dim -2): rotate components
        Wy = W[_SWAP]
        sy = _mc(Wy, -2)
        WLy = Wy + 0.5 * sy
        WRy = torch.roll(Wy - 0.5 * sy, -1, -2)
        Fy = hll_x(WLy, WRy, ch)[_SWAP]
        if D is not None:
            bx, by = W[3], W[4]
            # x faces (i+1/2, j)
            dyBx_c = (torch.roll(bx, -1, -2) - torch.roll(bx, 1, -2)) / (2 * dx)
            dxBy_c = (torch.roll(by, -1, -1) - torch.roll(by, 1, -1)) / (2 * dx)
            Dx = 0.5 * (D + torch.roll(D, -1, -1))
            Jx = (torch.roll(by, -1, -1) - by) / dx - 0.5 * (dyBx_c + torch.roll(dyBx_c, -1, -1))
            Ez = Dx * Jx
            byf = 0.5 * (by + torch.roll(by, -1, -1))
            Fx = Fx.clone()
            Fx[4] = Fx[4] - Ez
            Fx[5] = Fx[5] - Ez * byf
            # y faces (i, j+1/2)
            Dy = 0.5 * (D + torch.roll(D, -1, -2))
            Jy = 0.5 * (dxBy_c + torch.roll(dxBy_c, -1, -2)) - (torch.roll(bx, -1, -2) - bx) / dx
            Ez = Dy * Jy
            bxf = 0.5 * (bx + torch.roll(bx, -1, -2))
            Fy = Fy.clone()
            Fy[3] = Fy[3] + Ez
            Fy[5] = Fy[5] + Ez * bxf
        return -((Fx - torch.roll(Fx, 1, -1)) + (Fy - torch.roll(Fy, 1, -2))) / dx

    def floors(self, U):
        W = to_prim(U)
        E0, M0 = U[5].sum().double(), U[0].sum().double()
        bad = (W[0] < self.rf) | (W[5] < self.pf)
        W[0] = torch.clamp(W[0], min=self.rf)
        W[5] = torch.clamp(W[5], min=self.pf)
        U = torch.where(bad[None], to_cons(W), U)
        self.floor_E = self.floor_E + (U[5].sum().double() - E0) * self.dx ** 2
        self.floor_M = self.floor_M + (U[0].sum().double() - M0) * self.dx ** 2
        return U

    def step(self, U, dt, ch, D):
        """SSP-RK2 transport step + GLM damping (psi *= exp(-alpha ch dt / dx))."""
        U1 = self.floors(U + dt * self.rhs(U, ch, D))
        U2 = self.floors(0.5 * U + 0.5 * (U1 + dt * self.rhs(U1, ch, D)))
        U2[6] *= math.exp(-self.ga * ch * dt / self.dx)
        return U2

    def divb(self, U):
        """normalised div B residual: max |dBx/dx + dBy/dy| * dx / max|B| (central differences)."""
        bx, by = U[3], U[4]
        d = (torch.roll(bx, -1, -1) - torch.roll(bx, 1, -1) + torch.roll(by, -1, -2) - torch.roll(by, 1, -2)) / 2
        bm = torch.sqrt(bx * bx + by * by).max()
        return float(d.abs().max() / (bm + 1e-30)), float(d.abs().mean() / (torch.sqrt(bx * bx + by * by).mean() + 1e-30))
