# Bad Apple!! in a fusion plasma

The 6570 frames of the *Bad Apple!!* shadow-art video are used as the spatial pattern of an external heating source applied to a magnetised deuterium–tritium plasma. The plasma is evolved continuously with 2D resistive magnetohydrodynamics plus D-T fusion source terms; colour is ion temperature on a log scale, thin lines are magnetic field lines.

## Model

- 2D planar compressible resistive MHD (γ = 5/3, in-plane velocity and field), finite volume: HLL flux, MUSCL reconstruction (MC limiter), SSP-RK2, CFL 0.4, periodic box.
- Dedner GLM divergence cleaning (conservative form). Spitzer resistivity η(T) = 5.2×10⁻⁵ lnΛ / T_eV^1.5 Ω·m (lnΛ = 10), added as face fluxes so ohmic heating stays in the total-energy budget.
- D-T reaction rate n_D n_T ⟨σv⟩ with the Bosch–Hale (1992) parameterisation; 3.52 MeV alpha energy deposited through a Gaussian kernel (σ = 0.15 mm) as a finite-range approximation; 14.06 MeV neutrons leave; bremsstrahlung 5.35×10⁻³⁷ n_e² √T_keV W/m³.
- Third dimension approximated by end losses: internal energy relaxes to the cold-fuel state with τ_E = 2 frames; density and momentum relax to the fuel fill with τ_N = 15 frames.
- Drive: heating power density q₀ × (black-silhouette mask of the current frame, linearly interpolated between frames).

Parameters: n₀ = 3×10³⁰ m⁻³ (≈12 g/cm³), cold fuel 0.1 keV, box 6.4 × 4.8 mm, grid 1024×768 (Δx = 6.25 μm), 20.4 ps per video frame, initial sheared multi-current-sheet field ≈ 25 kT.

## Checks (`src/validate.py`, results in `evidence/validate.json`)

- Bosch–Hale ⟨σv⟩ vs. the paper's table: ≤ 0.016 % from 1 to 50 keV (1.1 % at 100 keV, the edge of the fit).
- Ideal ignition temperature (alpha heating = bremsstrahlung): 4.30 keV.
- Orszag–Tang vortex 256², t = 0.5, float64: mass / momentum / energy conserved to 1e-16; normalised ∇·B mean 8.8e-4.
- Resistive decay of a sinusoidal field vs. exp(−Dk²t): −0.25 %.
- GLM cleaning: an injected ∇·B error falls to 1.4 % of its initial value by t = 0.8.
- Production run (float32): per-frame mass and energy budgets, ∇·B residual, NaN count, peak temperature and fusion/heating power ratio are written to `telemetry.json`; summary in `evidence/full_report.md`.

## Limitations

- 2D, single temperature (Ti = Te), ideal-gas EOS; no degeneracy pressure, thermal conduction or radiation transport. End losses are a relaxation approximation; alpha deposition uses a fixed-width kernel; burn-up is not tracked.
- The silhouette only sets where heating is applied. Compressed cold fuel reaches a few hundred times n₀ and the field reaches ~10⁵ T, beyond any existing device; the numbers describe this hypothetical parameter set only.
- Colours are a log-temperature colour map, not a radiative-transfer spectrum.

## Running

```
python src/prep_mask.py <silhouette png dir> 1024 768 mask1024.bin.z
python src/validate.py evidence/validate.json cuda 256
python src/run.py --mask mask1024.bin.z --start 0 --end 6570 --out out/full    # CUDA GPU, ~1.2 s/frame on a T4
FONT_DIR=<dir with a CJK font> AUD=<song> bash src/compose.sh out/full 0 6570 master_4k.mp4 20M
```

Music: Bad Apple!! feat. nomico (Alstroemeria Records); silhouettes from the original shadow-art video (not included). Code under the MIT License.
