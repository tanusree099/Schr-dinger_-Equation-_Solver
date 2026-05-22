"""
=====================================================================
  SCHRÖDINGER EQUATION SOLVER — Quantum Wells & Energy Eigenvalues
  Author : Tanusree Saha
  Physics : B.Sc. Hons. Physics, Jogamaya Devi College
=====================================================================

WHAT THIS PROJECT DOES:
    Numerically solves the time-independent Schrödinger equation:
        -ℏ²/2m · d²ψ/dx² + V(x)ψ = Eψ
    for three quantum well potentials:
        1. Infinite Square Well (particle in a box)
        2. Finite Square Well
        3. Double Well (quantum tunnelling)

    Computes:
        - Energy eigenvalues (quantised energy levels)
        - Wavefunctions ψ(x) and probability densities |ψ|²
        - Expectation values ⟨x⟩, ⟨x²⟩, ⟨p⟩, ⟨p²⟩
        - Heisenberg Uncertainty: Δx · Δp ≥ ℏ/2
        - Tunnelling probability through a finite barrier

MATHEMATICAL METHOD:
    Finite Difference Method — discretise x into N grid points,
    replace d²ψ/dx² with (ψ_{i+1} - 2ψ_i + ψ_{i-1})/dx²,
    then diagonalise the resulting Hamiltonian matrix H.
    Eigenvalues → energies. Eigenvectors → wavefunctions.

PHYSICS CONCEPTS:
    - Wave-particle duality
    - Energy quantisation
    - Quantum tunnelling
    - Heisenberg Uncertainty Principle
    - Probability interpretation of ψ
    - Correspondence principle

RELEVANCE TO FINANCE:
    The same matrix diagonalisation and eigenvalue techniques
    appear in PCA (Principal Component Analysis) used for yield
    curve modelling and factor risk models at banks.
    Tunnelling mathematics maps to barrier option pricing.
=====================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigh
import warnings
warnings.filterwarnings('ignore')

# ── Physical Constants (SI units, scaled) ──
# We work in natural units: ℏ = 1, 2m = 1 for clarity
# Energy in units of E0 = ℏ²π²/2mL²
HBAR = 1.0
MASS = 0.5      # so ℏ²/2m = 1


# ─────────────────────────────────────────────
#  1. HAMILTONIAN MATRIX (FINITE DIFFERENCE)
# ─────────────────────────────────────────────

def build_hamiltonian(x, V):
    """
    Build the Hamiltonian matrix using the finite difference method.

    The kinetic energy operator T = -ℏ²/2m · d²/dx² is discretised:
        T_{ii}   =  ℏ²/m · 1/dx²      (diagonal)
        T_{i,i±1}= -ℏ²/2m · 1/dx²     (off-diagonal)

    H = T + V  where V is diagonal (potential energy at each point).

    Parameters
    ----------
    x : ndarray – spatial grid
    V : ndarray – potential energy at each grid point

    Returns
    -------
    H : ndarray – N×N Hamiltonian matrix
    """
    N  = len(x)
    dx = x[1] - x[0]

    # Kinetic energy: second-order finite difference
    diag     =  (HBAR**2 / MASS) * np.ones(N) / dx**2
    off_diag = -(HBAR**2 / MASS) * np.ones(N-1) / (2 * dx**2)

    H = np.diag(diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)

    # Add potential energy (diagonal)
    H += np.diag(V)

    return H


def solve_schrodinger(x, V, n_states=6):
    """
    Solve Hψ = Eψ by diagonalising H.

    Uses scipy.linalg.eigh (efficient for real symmetric matrices).
    Returns the n_states lowest energy eigenvalues and eigenvectors.

    Parameters
    ----------
    x        : ndarray – spatial grid
    V        : ndarray – potential
    n_states : int     – number of eigenstates to return

    Returns
    -------
    energies : ndarray – shape (n_states,) energy eigenvalues
    psi      : ndarray – shape (N, n_states) normalised wavefunctions
    """
    H = build_hamiltonian(x, V)
    N = len(x)
    dx = x[1] - x[0]

    # eigh returns eigenvalues in ascending order
    n_compute = min(n_states + 2, N - 1)
    energies, vecs = eigh(H, subset_by_index=[0, n_compute - 1])

    # Normalise: ∫|ψ|² dx = 1
    psi = np.zeros((N, n_states))
    for i in range(min(n_states, len(energies))):
        norm = np.sqrt(np.trapezoid(vecs[:, i]**2, x))
        psi[:, i] = vecs[:, i] / norm

    return energies[:n_states], psi


# ─────────────────────────────────────────────
#  2. POTENTIAL WELLS
# ─────────────────────────────────────────────

def infinite_square_well(x, L=10.0):
    """
    V(x) = 0 inside [0,L], ∞ outside.
    Analytical solution: E_n = n²π²ℏ²/2mL²
    """
    V = np.zeros_like(x)
    V[x <= 0]  = 1e6   # Approximate infinity
    V[x >= L]  = 1e6
    return V


def finite_square_well(x, L=10.0, V0=20.0):
    """
    V(x) = -V0 inside [-L/2, L/2], 0 outside.
    Supports bound states with E < 0 only if well is deep enough.
    """
    V = np.zeros_like(x)
    V[np.abs(x) > L/2] = 0.0
    V[np.abs(x) <= L/2] = -V0
    return V


def double_well(x, L=10.0, V0=15.0, barrier_width=2.0):
    """
    Two wells separated by a finite barrier.
    Demonstrates quantum tunnelling — particle can exist in both wells
    simultaneously (superposition) even if classically trapped.

    This is the basis of the quantum tunnel diode, flash memory,
    and nuclear fusion in stars.
    """
    V = np.full_like(x, V0)   # High walls outside
    # Left well
    V[(x >= -L) & (x <= -barrier_width/2)] = 0.0
    # Right well
    V[(x >= barrier_width/2) & (x <= L)] = 0.0
    # Barrier in the middle
    V[(x > -barrier_width/2) & (x < barrier_width/2)] = V0 * 0.6
    return V


# ─────────────────────────────────────────────
#  3. EXPECTATION VALUES & UNCERTAINTY
# ─────────────────────────────────────────────

def expectation_values(x, psi_n):
    """
    Compute quantum mechanical expectation values for a state ψ_n.

    ⟨A⟩ = ∫ ψ* A ψ dx

    Position: ⟨x⟩  = ∫ ψ* x ψ dx
    Position²:⟨x²⟩ = ∫ ψ* x² ψ dx
    Momentum: ⟨p⟩  = -iℏ ∫ ψ* dψ/dx dx  (→ 0 for real ψ)
    Momentum²:⟨p²⟩ = -ℏ² ∫ ψ* d²ψ/dx² dx

    Uncertainties:
        Δx = √(⟨x²⟩ - ⟨x⟩²)
        Δp = √(⟨p²⟩ - ⟨p⟩²)
        Heisenberg: Δx·Δp ≥ ℏ/2
    """
    dx   = x[1] - x[0]
    psi2 = psi_n**2

    x_exp  = np.trapezoid(psi2 * x,    x)
    x2_exp = np.trapezoid(psi2 * x**2, x)

    # Momentum²: use finite difference for d²ψ/dx²
    d2psi = np.gradient(np.gradient(psi_n, dx), dx)
    p2_exp = -HBAR**2 * np.trapezoid(psi_n * d2psi, x)

    delta_x = np.sqrt(max(x2_exp - x_exp**2, 0))
    delta_p = np.sqrt(max(p2_exp, 0))
    uncertainty = delta_x * delta_p

    return {
        '⟨x⟩'   : round(x_exp,  6),
        '⟨x²⟩'  : round(x2_exp, 6),
        '⟨p²⟩'  : round(p2_exp, 6),
        'Δx'     : round(delta_x,     6),
        'Δp'     : round(delta_p,     6),
        'Δx·Δp'  : round(uncertainty, 6),
        'ℏ/2'    : round(HBAR/2,      6),
        'Satisfies HUP': uncertainty >= HBAR/2 - 1e-3
    }


# ─────────────────────────────────────────────
#  4. TUNNELLING PROBABILITY
# ─────────────────────────────────────────────

def tunnelling_probability(E, V0, barrier_width, mass=0.5):
    """
    WKB (Wentzel-Kramers-Brillouin) approximation for tunnelling.

    When E < V0 (classically forbidden), the wavefunction decays
    exponentially inside the barrier:
        ψ ~ exp(-κx)  where κ = √(2m(V0-E))/ℏ

    Transmission probability:
        T ≈ exp(-2κd)   where d = barrier width

    This formula is used in:
        - Nuclear alpha decay (Gamow factor)
        - Scanning Tunnelling Microscope (STM)
        - Flash memory (Fowler-Nordheim tunnelling)
        - Barrier option pricing (financial analogy)
    """
    if E >= V0:
        return 1.0   # Classical transmission

    kappa = np.sqrt(2 * mass * (V0 - E)) / HBAR
    T     = np.exp(-2 * kappa * barrier_width)
    return T


# ─────────────────────────────────────────────
#  5. ANALYTICAL COMPARISON (INFINITE WELL)
# ─────────────────────────────────────────────

def analytical_infinite_well(n, L=10.0):
    """
    Exact analytical solution for infinite square well.
    E_n = n²π²ℏ²/(2mL²)

    Comparing numerical vs analytical validates our solver.
    """
    return (n**2 * np.pi**2 * HBAR**2) / (MASS * 2 * L**2)


# ─────────────────────────────────────────────
#  6. VISUALISATION
# ─────────────────────────────────────────────

def plot_all(results):
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor('#0D1117')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

    BG     = '#0D1117'
    PANEL  = '#161B22'
    GRID_C = '#2A2A3A'
    TEXT_C = '#E0E0E0'
    COLORS = ['#00C896','#4A9EFF','#FF6B6B','#FFD700','#C084FC','#FF9F43']

    well_names  = ['Infinite Square Well', 'Finite Square Well', 'Double Well (Tunnelling)']
    col_indices = [0, 1, 2]

    for col, (name, res) in enumerate(zip(well_names, results)):
        x, V, energies, psi = res['x'], res['V'], res['E'], res['psi']
        n_show = min(4, len(energies))

        # ── Row 0: Wavefunctions ──
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(PANEL)
        V_plot = np.clip(V, -30, 50)
        ax.plot(x, V_plot, color='white', linewidth=1.5, label='V(x)', zorder=3)
        for i in range(n_show):
            offset = energies[i]
            scale  = 2.5
            ax.plot(x, psi[:, i] * scale + offset,
                    color=COLORS[i], linewidth=1.4, label=f'ψ_{i+1}', alpha=0.9)
            ax.axhline(energies[i], color=COLORS[i], linewidth=0.6,
                       linestyle='--', alpha=0.4)
        ax.set_title(name, color=TEXT_C, fontsize=9, fontweight='bold')
        ax.set_xlabel('Position x', color=TEXT_C, fontsize=8)
        ax.set_ylabel('Energy / Wavefunction', color=TEXT_C, fontsize=8)
        ax.tick_params(colors=TEXT_C, labelsize=7)
        ax.grid(True, color=GRID_C, linewidth=0.4)
        ax.legend(fontsize=6.5, facecolor=PANEL, labelcolor=TEXT_C, loc='upper right')
        for s in ax.spines.values(): s.set_color(GRID_C)

        # ── Row 1: Probability Densities |ψ|² ──
        ax2 = fig.add_subplot(gs[1, col])
        ax2.set_facecolor(PANEL)
        for i in range(n_show):
            prob = psi[:, i]**2
            ax2.plot(x, prob, color=COLORS[i], linewidth=1.4,
                     label=f'|ψ_{i+1}|²', alpha=0.9)
            ax2.fill_between(x, prob, alpha=0.08, color=COLORS[i])
        ax2.set_title(f'Probability Densities |ψ_n|²', color=TEXT_C, fontsize=9, fontweight='bold')
        ax2.set_xlabel('Position x', color=TEXT_C, fontsize=8)
        ax2.set_ylabel('|ψ(x)|²', color=TEXT_C, fontsize=8)
        ax2.tick_params(colors=TEXT_C, labelsize=7)
        ax2.grid(True, color=GRID_C, linewidth=0.4)
        ax2.legend(fontsize=6.5, facecolor=PANEL, labelcolor=TEXT_C)
        for s in ax2.spines.values(): s.set_color(GRID_C)

    # ── Row 2, Col 0: Energy Level Diagram ──
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.set_facecolor(PANEL)
    res_inf = results[0]
    for i, E in enumerate(res_inf['E'][:6]):
        E_analytical = analytical_infinite_well(i+1)
        ax3.axhline(E, color=COLORS[i % len(COLORS)], linewidth=2,
                    xmin=0.1, xmax=0.45, label=f'n={i+1}: {E:.2f} (num)')
        ax3.axhline(E_analytical, color=COLORS[i % len(COLORS)], linewidth=2,
                    xmin=0.55, xmax=0.9, linestyle=':', alpha=0.7)
    ax3.set_xlim(0, 1)
    ax3.set_title('Energy Levels: Numerical vs Analytical\n(Infinite Well, solid=num, dot=exact)',
                  color=TEXT_C, fontsize=9, fontweight='bold')
    ax3.set_ylabel('Energy', color=TEXT_C, fontsize=8)
    ax3.set_xticks([0.275, 0.725])
    ax3.set_xticklabels(['Numerical', 'Analytical'], color=TEXT_C, fontsize=8)
    ax3.tick_params(colors=TEXT_C, labelsize=7)
    ax3.grid(True, color=GRID_C, linewidth=0.4, axis='y')
    for s in ax3.spines.values(): s.set_color(GRID_C)

    # ── Row 2, Col 1: Tunnelling Probability ──
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.set_facecolor(PANEL)
    V0      = 15.0
    E_range = np.linspace(0.1, V0 * 1.5, 300)
    for bw, color, lbl in [(1.0, '#00C896', 'd=1.0'),
                            (2.0, '#4A9EFF', 'd=2.0'),
                            (3.0, '#FF6B6B', 'd=3.0'),
                            (4.0, '#FFD700', 'd=4.0')]:
        T = [tunnelling_probability(e, V0, bw) for e in E_range]
        ax4.semilogy(E_range, T, color=color, linewidth=1.6, label=f'Barrier width {lbl}')
    ax4.axvline(V0, color='white', linewidth=1, linestyle='--', alpha=0.5, label=f'V₀={V0}')
    ax4.set_title('Tunnelling Probability vs Energy (WKB)',
                  color=TEXT_C, fontsize=9, fontweight='bold')
    ax4.set_xlabel('Particle Energy E', color=TEXT_C, fontsize=8)
    ax4.set_ylabel('Transmission T (log scale)', color=TEXT_C, fontsize=8)
    ax4.tick_params(colors=TEXT_C, labelsize=7)
    ax4.grid(True, color=GRID_C, linewidth=0.4)
    ax4.legend(fontsize=7, facecolor=PANEL, labelcolor=TEXT_C)
    for s in ax4.spines.values(): s.set_color(GRID_C)

    # ── Row 2, Col 2: Heisenberg Uncertainty ──
    ax5 = fig.add_subplot(gs[2, 2])
    ax5.set_facecolor(PANEL)
    res_inf = results[0]
    ns      = range(1, min(7, len(res_inf['E'])+1))
    dx_vals, dp_vals, prod_vals = [], [], []
    for i, n in enumerate(ns):
        ev = expectation_values(res_inf['x'], res_inf['psi'][:, i])
        dx_vals.append(ev['Δx'])
        dp_vals.append(ev['Δp'])
        prod_vals.append(ev['Δx·Δp'])
    ax5.bar(list(ns), prod_vals, color='#4A9EFF', alpha=0.75, label='Δx·Δp (numerical)')
    ax5.axhline(HBAR/2, color='#FF6B6B', linewidth=2, linestyle='--',
                label=f'ℏ/2 = {HBAR/2:.2f} (HUP lower bound)')
    ax5.set_title('Heisenberg Uncertainty Principle\nΔx·Δp ≥ ℏ/2',
                  color=TEXT_C, fontsize=9, fontweight='bold')
    ax5.set_xlabel('Quantum Number n', color=TEXT_C, fontsize=8)
    ax5.set_ylabel('Δx·Δp', color=TEXT_C, fontsize=8)
    ax5.tick_params(colors=TEXT_C, labelsize=7)
    ax5.grid(True, color=GRID_C, linewidth=0.4, axis='y')
    ax5.legend(fontsize=7.5, facecolor=PANEL, labelcolor=TEXT_C)
    for s in ax5.spines.values(): s.set_color(GRID_C)

    fig.suptitle("Schrödinger Equation Solver — Quantum Wells, Energy Eigenvalues & Tunnelling",
                 color=TEXT_C, fontsize=13, fontweight='bold', y=1.01)

    plt.savefig('/mnt/user-data/outputs/schrodinger_solver.png',
                dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print("Chart saved.")


# ─────────────────────────────────────────────
#  7. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 65)
    print("  SCHRÖDINGER EQUATION SOLVER — Quantum Wells")
    print("=" * 65)

    N  = 1000
    results = []

    # ── 1. Infinite Square Well ──
    print("\n── 1. Infinite Square Well ──")
    L  = 10.0
    x1 = np.linspace(0, L, N)
    V1 = infinite_square_well(x1, L)
    E1, psi1 = solve_schrodinger(x1, V1, n_states=6)
    results.append({'x': x1, 'V': V1, 'E': E1, 'psi': psi1})

    print(f"\n  {'n':>4}  {'E_numerical':>14}  {'E_analytical':>14}  {'Error %':>10}")
    for i in range(6):
        E_a = analytical_infinite_well(i+1, L)
        err = abs(E1[i] - E_a) / E_a * 100
        print(f"  {i+1:>4}  {E1[i]:>14.6f}  {E_a:>14.6f}  {err:>9.4f}%")

    print("\n  Heisenberg Uncertainty (ground state n=1):")
    ev = expectation_values(x1, psi1[:, 0])
    for k, v in ev.items():
        print(f"    {k:>12} : {v}")

    # ── 2. Finite Square Well ──
    print("\n── 2. Finite Square Well ──")
    x2 = np.linspace(-15, 15, N)
    V2 = finite_square_well(x2, L=8.0, V0=20.0)
    E2, psi2 = solve_schrodinger(x2, V2, n_states=6)
    results.append({'x': x2, 'V': V2, 'E': E2, 'psi': psi2})

    print(f"\n  Bound state energies (E < 0 means bound):")
    for i, e in enumerate(E2):
        bound = "BOUND" if e < 0 else "continuum"
        print(f"    n={i+1}: E = {e:.4f}  [{bound}]")

    # ── 3. Double Well ──
    print("\n── 3. Double Well (Quantum Tunnelling) ──")
    x3 = np.linspace(-12, 12, N)
    V3 = double_well(x3, L=10.0, V0=15.0, barrier_width=2.0)
    E3, psi3 = solve_schrodinger(x3, V3, n_states=6)
    results.append({'x': x3, 'V': V3, 'E': E3, 'psi': psi3})

    print(f"\n  Energy splitting (tunnelling signature):")
    for i in range(0, min(4, len(E3)-1), 2):
        splitting = E3[i+1] - E3[i]
        print(f"    Pair (n={i+1},n={i+2}): E={E3[i]:.4f}, {E3[i+1]:.4f}  "
              f"→ splitting = {splitting:.6f}")

    print("\n  Tunnelling probability (WKB) for ground state through barrier:")
    for bw in [1.0, 2.0, 3.0, 4.0]:
        T = tunnelling_probability(E=5.0, V0=15.0, barrier_width=bw)
        print(f"    Barrier width {bw:.1f}: T = {T:.6f}  ({T*100:.4f}%)")

    print("\n── Generating Charts ──")
    plot_all(results)
    print("\nDone.")
