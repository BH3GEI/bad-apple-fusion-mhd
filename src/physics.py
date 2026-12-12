# D-T fusion source terms in code units for the MHD solver.
# Units: n0 ions/m^3 (D:T = 1:1, Z = 1, n_e = n_i), rho0 = n0 * 2.5 u, p0 = n0 * 1 keV, u0 = sqrt(p0/rho0),
# L_ref = 1 mm, t0 = L_ref / u0, B_unit = sqrt(mu0 p0). Then n/n0 = rho, T[keV] = p / (2 rho) (Ti = Te).
import math
import torch

KEV = 1.602176634e-16          # J
AMU = 1.66053906660e-27
MU0 = 1.25663706212e-6
E_ALPHA = 3.52e3 * KEV         # 3.52 MeV
E_NEUT = 14.06e3 * KEV         # 14.06 MeV


class Units:
    def __init__(self, n0=2e30, L=1e-3):
        self.n0, self.L = n0, L
        self.rho0 = n0 * 2.5 * AMU
        self.p0 = n0 * KEV
        self.u0 = math.sqrt(self.p0 / self.rho0)
        self.t0 = L / self.u0
        self.B0 = math.sqrt(MU0 * self.p0)
        self.P0 = self.p0 / self.t0          # W/m^3 per code power density unit
        self.E0 = self.p0 * L * L            # J/m (energy per unit depth) per code energy unit in 2D

    def describe(self):
        return dict(n0_m3=self.n0, rho0_g_cc=self.rho0 / 1e3, p0_Pa=self.p0, u0_m_s=self.u0, L_ref_m=self.L,
                    t0_s=self.t0, B_unit_T=self.B0, P_unit_W_m3=self.P0)


# Bosch & Hale, Nucl. Fusion 32 (1992) 611, D(t,n)4He parameterisation, valid 0.2-100 keV, <sigma v> in cm^3/s
_BG, _MRC2 = 34.3827, 1124656.0
_C = (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5)


def sigv_dt(T):
    """<sigma v>_DT in m^3/s for ion temperature T in keV (tensor or float). Zero below 0.2 keV, clamped at 100 keV."""
    if not torch.is_tensor(T):
        T = torch.tensor(float(T), dtype=torch.float64)
    Tc = torch.clamp(T, 0.2, 100.0)
    C1, C2, C3, C4, C5, C6, C7 = _C
    th = Tc / (1 - Tc * (C2 + Tc * (C4 + Tc * C6)) / (1 + Tc * (C3 + Tc * (C5 + Tc * C7))))
    xi = (_BG * _BG / (4 * th)) ** (1.0 / 3.0)
    sv = C1 * th * torch.sqrt(xi / (_MRC2 * Tc ** 3)) * torch.exp(-3 * xi) * 1e-6
    return torch.where(T < 0.2, torch.zeros_like(sv), sv)


def p_brems(n, T):
    """bremsstrahlung W/m^3 (Z=1, n_e = n_i = n), NRL formulary: 5.35e-37 n_e^2 sqrt(T_keV)"""
    return 5.35e-37 * n * n * torch.sqrt(torch.clamp(T, min=0))


def eta_spitzer(T, lnL=10.0):
    """Spitzer parallel resistivity, Ohm m (Z=1): 5.2e-5 lnL / T_eV^1.5"""
    return 5.2e-5 * lnL / (torch.clamp(T, min=1e-3) * 1e3) ** 1.5


class Sources:
    """Operator-split volumetric sources: external drive, alpha heating (Gaussian deposition kernel for finite alpha
    range), bremsstrahlung, third-dimension end losses (energy/momentum relax to the cold state, density refuelled
    towards n0). All energy exchanges are accumulated as budget terms (code energy per unit depth)."""

    def __init__(self, units, H, W, dx, dev, q0, Tc, tauE, tauN, sig_alpha, Dmax, dtype=torch.float32):
        self.u, self.dx, self.q0, self.Tc, self.tauE, self.tauN, self.Dmax = units, dx, q0, Tc, tauE, tauN, Dmax
        ky = torch.fft.fftfreq(H, d=dx, device=dev, dtype=torch.float64) * 2 * math.pi
        kx = torch.fft.rfftfreq(W, d=dx, device=dev, dtype=torch.float64) * 2 * math.pi
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        self.kern = torch.exp(-0.5 * k2 * sig_alpha ** 2).to(dtype) if sig_alpha > 0 else None
        z = lambda: torch.zeros((), device=dev, dtype=torch.float64)
        self.budget = dict(drive=z(), alpha=z(), brems=z(), endloss=z(), refuel=z(), neutron=z())
        self.mass_refuel = z()

    def blur(self, f):
        if self.kern is None:
            return f
        return torch.fft.irfft2(torch.fft.rfft2(f) * self.kern, s=f.shape)

    def rates(self, rho, T):
        """returns (P_alpha, P_neutron, P_brems) in code power units (constants folded in float64 to avoid fp32 overflow)"""
        n0 = self.u.n0
        ca = 0.25 * n0 * n0 * E_ALPHA / self.u.P0
        cn = 0.25 * n0 * n0 * E_NEUT / self.u.P0
        cb = 5.35e-37 * n0 * n0 / self.u.P0
        r2sv = rho * rho * sigv_dt(T)
        return ca * r2sv, cn * r2sv, cb * rho * rho * torch.sqrt(torch.clamp(T, min=0))

    def diffusivity(self, T):
        """Spitzer magnetic diffusivity eta/mu0 in code units, capped at Dmax for the explicit step"""
        D = eta_spitzer(T) / MU0 * self.u.t0 / self.u.L ** 2
        return torch.clamp(D, max=self.Dmax)

    def apply(self, U, dt, mask):
        a = self.dx ** 2
        r = U[0]
        mx, my = U[1], U[2]
        B2 = 0.5 * (U[3] ** 2 + U[4] ** 2)
        ke = 0.5 * (mx * mx + my * my) / r
        e = U[5] - ke - B2                                     # internal energy density = 3 rho T
        T = e / (3 * r)
        Pa, Pn, Pb = self.rates(r, T)
        qd = self.q0 * mask
        dep = self.blur(Pa)
        Pb = torch.minimum(Pb, 0.5 * e / dt)                   # never radiate more than half the internal energy per step
        e = e + dt * (qd + dep - Pb)
        self.budget['drive'] += qd.sum().double() * dt * a
        self.budget['alpha'] += Pa.sum().double() * dt * a
        self.budget['neutron'] += Pn.sum().double() * dt * a
        self.budget['brems'] -= Pb.sum().double() * dt * a
        # end losses (third dimension): internal energy -> cold state on tauE (conduction to end walls), flow damped on tauN
        f = 1 - math.exp(-dt / self.tauE)
        ecold = 3 * r * self.Tc
        de = -(e - ecold) * f
        fm = 1 - math.exp(-dt / self.tauN)              # momentum leaves with the exchanged fuel
        mx2, my2 = mx * (1 - fm), my * (1 - fm)
        ke2 = 0.5 * (mx2 * mx2 + my2 * my2) / r
        self.budget['endloss'] += (de.sum() + (ke2 - ke).sum()).double() * a
        e = e + de
        # refuelling / end outflow: density relaxes to n0; added fuel is cold and at rest, removed fuel takes its share
        g = 1 - math.exp(-dt / self.tauN)
        dr = (1 - r) * g
        Etot_old = e + ke2 + B2
        sc = torch.where(dr < 0, 1 + dr / r, torch.ones_like(r))
        r2 = r + dr
        mx3, my3 = mx2 * sc, my2 * sc
        e3 = torch.where(dr < 0, e * sc, e + 3 * self.Tc * dr)
        ke3 = 0.5 * (mx3 * mx3 + my3 * my3) / r2
        E3 = e3 + ke3 + B2
        self.budget['refuel'] += (E3 - Etot_old).sum().double() * a
        self.mass_refuel += dr.sum().double() * a
        return torch.stack([r2, mx3, my3, U[3], U[4], E3, U[6]]), (Pa, Pn, Pb, T)
