import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from .constants import V_CRUISE, CR_RANGE, PR_RANGE, PHI_OTTO_RANGE, PHI_BRAYTON_RANGE, ALT_RANGE
from .atmosphere import isa, isa_table
from .otto_cycle import OttoCycle
from .brayton_cycle import BraytonCycle
from .emissions import (
    const_volume_kinetic, const_pressure_kinetic,
    ignition_delay_sweep, ignition_delay_pressure_sweep,
    sensitivity_analysis, nox_vs_residence_time,
    emissions_vs_temperature, otto_kinetic,
)

RESULTS_DIR = Path(__file__).parent.parent / 'results'
OTTO_COLOR = '#2166ac'
BRAYTON_COLOR = '#b2182b'

plt.rcParams.update({
    'figure.figsize': (8, 5),
    'font.size': 11,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


def _save(fig, name):
    fig.savefig(RESULTS_DIR / name)
    plt.close(fig)


# ================================================================
# PRIMARY: Kinetics & Emissions
# ================================================================

def plot_species_evolution_otto():
    """Full species evolution during Otto combustion event."""
    r = const_volume_kinetic(1150, 20e5, phi=1.0, t_end=0.005, n_points=1000)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Temperature
    axes[0, 0].plot(r['time'] * 1e3, r['T'], 'r-', linewidth=2)
    axes[0, 0].axvline(r['tau_ign'] * 1e3, color='gray', ls='--', alpha=0.7, label=f'Ignition ({r["tau_ign"]*1e3:.2f} ms)')
    axes[0, 0].set_xlabel('Time [ms]')
    axes[0, 0].set_ylabel('Temperature [K]')
    axes[0, 0].set_title('Temperature History')
    axes[0, 0].legend()

    # Reactants consumption
    for sp, color in [('C3H8', '#1b7837'), ('O2', '#2166ac')]:
        if sp in r['species']:
            axes[0, 1].plot(r['time'] * 1e3, r['species'][sp], color=color, linewidth=2, label=sp)
    axes[0, 1].set_xlabel('Time [ms]')
    axes[0, 1].set_ylabel('Mole Fraction')
    axes[0, 1].set_title('Reactant Consumption')
    axes[0, 1].legend()

    # Major products
    for sp, color in [('CO2', '#d6604d'), ('H2O', '#4393c3'), ('CO', 'gray')]:
        if sp in r['species']:
            axes[1, 0].plot(r['time'] * 1e3, r['species'][sp], color=color, linewidth=2, label=sp)
    axes[1, 0].set_xlabel('Time [ms]')
    axes[1, 0].set_ylabel('Mole Fraction')
    axes[1, 0].set_title('Major Products Formation')
    axes[1, 0].legend()

    # Radicals and NOx
    for sp, color, scale in [('OH', '#e08214', 1), ('H', '#542788', 1), ('NO', 'red', 1)]:
        if sp in r['species']:
            axes[1, 1].plot(r['time'] * 1e3, r['species'][sp] * 1e6 * scale,
                           color=color, linewidth=2, label=f'{sp}')
    axes[1, 1].set_xlabel('Time [ms]')
    axes[1, 1].set_ylabel('Mole Fraction [ppm]')
    axes[1, 1].set_title('Radicals (OH, H) and NO')
    axes[1, 1].legend()

    fig.suptitle('Constant-Volume Combustion Kinetics (Otto, φ=1.0, T₀=1150 K, P₀=20 bar)', fontsize=13)
    plt.tight_layout()
    _save(fig, 'species_evolution_otto.png')


def plot_species_evolution_brayton():
    """Full species evolution during Brayton (const-P) combustion."""
    r = const_pressure_kinetic(1100, 10e5, phi=0.4, t_end=0.01, n_points=1000)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(r['time'] * 1e3, r['T'], 'r-', linewidth=2)
    axes[0, 0].axvline(r['tau_ign'] * 1e3, color='gray', ls='--', alpha=0.7, label=f'Ignition ({r["tau_ign"]*1e3:.2f} ms)')
    axes[0, 0].set_xlabel('Time [ms]')
    axes[0, 0].set_ylabel('Temperature [K]')
    axes[0, 0].set_title('Temperature History')
    axes[0, 0].legend()

    for sp, color in [('C3H8', '#1b7837'), ('O2', '#2166ac')]:
        if sp in r['species']:
            axes[0, 1].plot(r['time'] * 1e3, r['species'][sp], color=color, linewidth=2, label=sp)
    axes[0, 1].set_xlabel('Time [ms]')
    axes[0, 1].set_ylabel('Mole Fraction')
    axes[0, 1].set_title('Reactant Consumption')
    axes[0, 1].legend()

    for sp, color in [('CO2', '#d6604d'), ('H2O', '#4393c3'), ('CO', 'gray')]:
        if sp in r['species']:
            axes[1, 0].plot(r['time'] * 1e3, r['species'][sp], color=color, linewidth=2, label=sp)
    axes[1, 0].set_xlabel('Time [ms]')
    axes[1, 0].set_ylabel('Mole Fraction')
    axes[1, 0].set_title('Major Products Formation')
    axes[1, 0].legend()

    for sp, color in [('OH', '#e08214'), ('H', '#542788'), ('NO', 'red')]:
        if sp in r['species']:
            axes[1, 1].plot(r['time'] * 1e3, r['species'][sp] * 1e6,
                           color=color, linewidth=2, label=sp)
    axes[1, 1].set_xlabel('Time [ms]')
    axes[1, 1].set_ylabel('Mole Fraction [ppm]')
    axes[1, 1].set_title('Radicals (OH, H) and NO')
    axes[1, 1].legend()

    fig.suptitle('Constant-Pressure Combustion Kinetics (Brayton, φ=0.4, T₀=1100 K, P₀=10 bar)', fontsize=13)
    plt.tight_layout()
    _save(fig, 'species_evolution_brayton.png')


def plot_cv_vs_cp_kinetics():
    """Direct comparison: const-volume vs const-pressure combustion kinetics."""
    r_cv = const_volume_kinetic(1150, 15e5, phi=1.0, t_end=0.005, n_points=1000)
    r_cp = const_pressure_kinetic(1150, 15e5, phi=1.0, t_end=0.005, n_points=1000)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(r_cv['time'] * 1e6, r_cv['T'], color=OTTO_COLOR, linewidth=2, label='Const. Volume (Otto)')
    axes[0].plot(r_cp['time'] * 1e6, r_cp['T'], color=BRAYTON_COLOR, linewidth=2, label='Const. Pressure (Brayton)')
    axes[0].set_xlabel('Time [μs]')
    axes[0].set_ylabel('Temperature [K]')
    axes[0].set_title('Temperature Rise: CV vs CP')
    axes[0].legend()

    axes[1].plot(r_cv['time'] * 1e6, r_cv['species'].get('CO', np.zeros(1000)) * 1e6,
                color=OTTO_COLOR, linewidth=2, label='CV')
    axes[1].plot(r_cp['time'] * 1e6, r_cp['species'].get('CO', np.zeros(1000)) * 1e6,
                color=BRAYTON_COLOR, linewidth=2, label='CP')
    axes[1].set_xlabel('Time [μs]')
    axes[1].set_ylabel('CO [ppm]')
    axes[1].set_title('CO Formation: CV vs CP')
    axes[1].legend()

    axes[2].plot(r_cv['time'] * 1e6, r_cv['species'].get('NO', np.zeros(1000)) * 1e6,
                color=OTTO_COLOR, linewidth=2, label='CV')
    axes[2].plot(r_cp['time'] * 1e6, r_cp['species'].get('NO', np.zeros(1000)) * 1e6,
                color=BRAYTON_COLOR, linewidth=2, label='CP')
    axes[2].set_xlabel('Time [μs]')
    axes[2].set_ylabel('NO [ppm]')
    axes[2].set_title('Thermal NOx: CV vs CP')
    axes[2].legend()

    fig.suptitle('Constant-Volume vs Constant-Pressure Combustion (same initial: 1150 K, 15 bar, φ=1.0)', fontsize=12)
    plt.tight_layout()
    _save(fig, 'cv_vs_cp_kinetics.png')


def plot_ignition_delay_temperature():
    """Ignition delay vs temperature (Arrhenius-type plot)."""
    T_range = np.arange(900, 1601, 50)

    r_cv = ignition_delay_sweep(T_range, 15e5, phi=1.0, reactor_type='CV', t_end=0.5)
    r_cp = ignition_delay_sweep(T_range, 15e5, phi=1.0, reactor_type='CP', t_end=0.5)

    fig, ax = plt.subplots()
    ax.semilogy(1000 / r_cv['T_init'], r_cv['tau_ign'] * 1e3, 'o-',
                color=OTTO_COLOR, label='Const. Volume (Otto)')
    ax.semilogy(1000 / r_cp['T_init'], r_cp['tau_ign'] * 1e3, 's-',
                color=BRAYTON_COLOR, label='Const. Pressure (Brayton)')
    ax.set_xlabel('1000/T [1/K]')
    ax.set_ylabel('Ignition Delay [ms]')
    ax.set_title('Ignition Delay vs Temperature (C₃H₈/air, P=15 bar, φ=1.0)')

    ax2 = ax.twiny()
    t_ticks = np.array([900, 1000, 1100, 1200, 1400, 1600])
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(1000 / t_ticks)
    ax2.set_xticklabels([f'{t}' for t in t_ticks])
    ax2.set_xlabel('Temperature [K]')

    ax.legend()
    _save(fig, 'ignition_delay_temperature.png')


def plot_ignition_delay_pressure():
    """Ignition delay vs pressure."""
    P_range = np.arange(5e5, 35e5, 2.5e5)

    r_cv = ignition_delay_pressure_sweep(1200, P_range, phi=1.0, reactor_type='CV', t_end=0.1)
    r_cp = ignition_delay_pressure_sweep(1200, P_range, phi=1.0, reactor_type='CP', t_end=0.1)

    fig, ax = plt.subplots()
    ax.semilogy(r_cv['P_init'] / 1e5, r_cv['tau_ign'] * 1e3, 'o-',
                color=OTTO_COLOR, label='Const. Volume (Otto)')
    ax.semilogy(r_cp['P_init'] / 1e5, r_cp['tau_ign'] * 1e3, 's-',
                color=BRAYTON_COLOR, label='Const. Pressure (Brayton)')
    ax.set_xlabel('Initial Pressure [bar]')
    ax.set_ylabel('Ignition Delay [ms]')
    ax.set_title('Ignition Delay vs Pressure (C₃H₈/air, T=1200 K, φ=1.0)')
    ax.legend()
    _save(fig, 'ignition_delay_pressure.png')


def plot_ignition_delay_phi():
    """Ignition delay vs equivalence ratio."""
    phi_range = np.arange(0.5, 1.51, 0.1)
    tau_cv = []
    tau_cp = []
    for phi in phi_range:
        r = const_volume_kinetic(1200, 15e5, phi, t_end=0.05, n_points=5000)
        tau_cv.append(r['tau_ign'])
        r = const_pressure_kinetic(1200, 15e5, phi, t_end=0.05, n_points=5000)
        tau_cp.append(r['tau_ign'])

    fig, ax = plt.subplots()
    ax.plot(phi_range, np.array(tau_cv) * 1e3, 'o-', color=OTTO_COLOR, label='Const. Volume (Otto)')
    ax.plot(phi_range, np.array(tau_cp) * 1e3, 's-', color=BRAYTON_COLOR, label='Const. Pressure (Brayton)')
    ax.set_xlabel('Equivalence Ratio φ')
    ax.set_ylabel('Ignition Delay [ms]')
    ax.set_title('Ignition Delay vs Equivalence Ratio (C₃H₈/air, T=1200 K, P=15 bar)')
    ax.legend()
    _save(fig, 'ignition_delay_phi.png')


def plot_nox_residence_time():
    """NOx formation vs residence time - critical for combustor design."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for T, color, ls in [(1100, '#fdae61', '-'), (1300, '#f46d43', '-'), (1500, '#d73027', '-')]:
        r = nox_vs_residence_time(T, 10e5, phi=0.4, t_end=0.05, n_points=500)
        ax1.plot(r['time'] * 1e3, r['NOx'] * 1e6, color=color, ls=ls,
                linewidth=2, label=f'T₀ = {T} K')

    ax1.set_xlabel('Residence Time [ms]')
    ax1.set_ylabel('NOx [ppm]')
    ax1.set_title('NOx vs Residence Time (P=10 bar, φ=0.4)')
    ax1.legend()

    for phi, color in [(0.3, '#4575b4'), (0.5, '#74add1'), (0.8, '#fdae61'), (1.0, '#d73027')]:
        r = nox_vs_residence_time(1300, 10e5, phi, t_end=0.05, n_points=500)
        ax2.plot(r['time'] * 1e3, r['NOx'] * 1e6, color=color,
                linewidth=2, label=f'φ = {phi:.1f}')

    ax2.set_xlabel('Residence Time [ms]')
    ax2.set_ylabel('NOx [ppm]')
    ax2.set_title('NOx vs Residence Time (T₀=1300 K, P=10 bar)')
    ax2.legend()

    fig.suptitle('Thermal NOx Formation Kinetics (Constant-Pressure Reactor)', fontsize=13)
    plt.tight_layout()
    _save(fig, 'nox_residence_time.png')


def plot_emissions_vs_peak_temp():
    """Final emissions as function of peak combustion temperature."""
    T_range = np.arange(900, 1601, 50)

    r_cv = emissions_vs_temperature(T_range, 15e5, phi=1.0, reactor_type='CV', t_end=0.1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(r_cv['T_peak'], r_cv['CO'] * 1e6, 'o-', color='gray', linewidth=2)
    ax1.set_xlabel('Peak Combustion Temperature [K]')
    ax1.set_ylabel('CO [ppm]')
    ax1.set_title('CO vs Peak Temperature')

    ax2.plot(r_cv['T_peak'], r_cv['NO'] * 1e6, 's-', color='red', linewidth=2, label='NO')
    ax2.plot(r_cv['T_peak'], r_cv['NO2'] * 1e6, '^-', color='orange', linewidth=2, label='NO₂')
    ax2.set_xlabel('Peak Combustion Temperature [K]')
    ax2.set_ylabel('NOx [ppm]')
    ax2.set_title('NOx vs Peak Temperature')
    ax2.legend()

    fig.suptitle('Emissions vs Peak Temperature (CV reactor, φ=1.0, P=15 bar)', fontsize=13)
    plt.tight_layout()
    _save(fig, 'emissions_vs_peak_temp.png')


def plot_sensitivity():
    """Top reactions affecting ignition delay."""
    print('  Running sensitivity analysis (this takes ~1 min)...')
    r = sensitivity_analysis(1150, 15e5, phi=1.0, n_top=15)

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(r['reactions']))
    colors = ['#d73027' if s < 0 else '#4575b4' for s in r['sensitivity']]

    ax.barh(y_pos, r['sensitivity'] * 100, color=colors, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(r['reactions'], fontsize=9)
    ax.set_xlabel('Sensitivity of Ignition Delay [%]')
    ax.set_title(f'Ignition Delay Sensitivity (τ_base = {r["tau_base"]*1e3:.3f} ms)\n'
                 f'C₃H₈/air, T=1150 K, P=15 bar, φ=1.0')
    ax.axvline(0, color='black', linewidth=0.5)

    ax.annotate('Red = promotes ignition\nBlue = inhibits ignition',
                xy=(0.98, 0.02), xycoords='axes fraction', ha='right', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    _save(fig, 'sensitivity_analysis.png')


# ================================================================
# PROPULSION: Overall efficiency and range
# ================================================================

def plot_propulsive_efficiency():
    """Propulsive efficiency comparison: propeller vs turbojet."""
    from .propulsion import (mission_comparison, propeller_efficiency,
                             turbojet_propulsive_efficiency, helical_tip_mach,
                             overall_efficiency, breguet_range)
    from .atmosphere import isa

    r = mission_comparison()
    Ma = r['Ma']
    T_amb, _, _ = isa(1500)
    a = np.sqrt(1.4 * 287.058 * T_amb)

    # Two propeller variants
    eta_conv = propeller_efficiency(Ma, tip_speed_ratio=1.3)
    eta_hs = propeller_efficiency(Ma, tip_speed_ratio=0.9)
    eta_jet = r['eta_prop_jet']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Propulsive efficiency
    axes[0].plot(Ma, eta_conv * 100, '-', color=OTTO_COLOR, lw=2, alpha=0.6,
                 label='Propeller (conv., TSR=1.3)')
    axes[0].plot(Ma, eta_hs * 100, '-', color=OTTO_COLOR, lw=2.5,
                 label='Propeller (high-speed, TSR=0.9)')
    axes[0].plot(Ma, eta_jet * 100, '-', color=BRAYTON_COLOR, lw=2,
                 label='Turbojet (Froude)')
    axes[0].axvline(r['Ma_cruise'], color='gray', ls='--', alpha=0.7,
                    label=f'Cruise Ma={r["Ma_cruise"]:.2f}')
    axes[0].set_xlabel('Flight Mach Number')
    axes[0].set_ylabel('Propulsive Efficiency [%]')
    axes[0].set_title('Propulsive Efficiency')
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0, 100)

    # Annotate tip Mach
    Ma_c = r['Ma_cruise']
    Mt_conv = helical_tip_mach(Ma_c, 1.3)
    Mt_hs = helical_tip_mach(Ma_c, 0.9)
    axes[0].annotate(f'Ma_tip={Mt_conv:.2f}', xy=(Ma_c, propeller_efficiency(Ma_c, 1.3)*100),
                     xytext=(15, 15), textcoords='offset points', fontsize=8,
                     color=OTTO_COLOR, alpha=0.7)
    axes[0].annotate(f'Ma_tip={Mt_hs:.2f}', xy=(Ma_c, propeller_efficiency(Ma_c, 0.9)*100),
                     xytext=(15, -20), textcoords='offset points', fontsize=8,
                     color=OTTO_COLOR)

    # Panel 2: Overall efficiency (using high-speed propeller as default)
    eta_th_piston = 0.43
    eta_th_jet = 0.45
    ov_conv = overall_efficiency(eta_th_piston, eta_conv)
    ov_hs = overall_efficiency(eta_th_piston, eta_hs)
    ov_jet = overall_efficiency(eta_th_jet, eta_jet)

    axes[1].plot(Ma, ov_conv * 100, '-', color=OTTO_COLOR, lw=2, alpha=0.6,
                 label='Piston + conv. prop.')
    axes[1].plot(Ma, ov_hs * 100, '-', color=OTTO_COLOR, lw=2.5,
                 label='Piston + HS prop.')
    axes[1].plot(Ma, ov_jet * 100, '-', color=BRAYTON_COLOR, lw=2,
                 label='Turbojet')
    axes[1].axvline(r['Ma_cruise'], color='gray', ls='--', alpha=0.7)
    axes[1].set_xlabel('Flight Mach Number')
    axes[1].set_ylabel('Overall Efficiency [%]')
    axes[1].set_title('Overall Efficiency (η_thermal × η_propulsive)')
    axes[1].legend(fontsize=8)

    # Panel 3: Range
    LHV_a = 44.65e6
    LHV_j = 43.0e6
    LD = 12.0
    ff = 0.3
    range_conv = breguet_range(ov_conv, LHV_a, LD, ff) / 1e3
    range_hs = breguet_range(ov_hs, LHV_a, LD, ff) / 1e3
    range_jet = breguet_range(ov_jet, LHV_j, LD, ff) / 1e3

    axes[2].plot(Ma, range_conv, '-', color=OTTO_COLOR, lw=2, alpha=0.6,
                 label='Piston + conv. prop.')
    axes[2].plot(Ma, range_hs, '-', color=OTTO_COLOR, lw=2.5,
                 label='Piston + HS prop.')
    axes[2].plot(Ma, range_jet, '-', color=BRAYTON_COLOR, lw=2,
                 label='Turbojet')
    axes[2].axvline(r['Ma_cruise'], color='gray', ls='--', alpha=0.7)
    axes[2].set_xlabel('Flight Mach Number')
    axes[2].set_ylabel('Breguet Range [km]')
    axes[2].set_title('Estimated Range (L/D=12, fuel frac.=30%)')
    axes[2].legend(fontsize=8)

    fig.suptitle('Propulsion Comparison: Effect of Helical Tip Mach Number', fontsize=13)
    plt.tight_layout()
    _save(fig, 'propulsion_comparison.png')


# ================================================================
# SECONDARY: Thermodynamic cycle parametrics
# ================================================================

def plot_otto_eta_vs_CR(otto):
    fig, ax = plt.subplots()
    for phi in [0.8, 1.0, 1.2]:
        r = otto.sweep_CR(phi=phi)
        ax.plot(r['CR'], np.array(r['eta']) * 100, 'o-', label=f'$\\phi$ = {phi:.1f}')
    ax.set_xlabel('Compression Ratio')
    ax.set_ylabel('Thermal Efficiency [%]')
    ax.set_title('Otto Cycle: Efficiency vs Compression Ratio')
    ax.legend()
    _save(fig, 'otto_eta_vs_CR.png')


def plot_otto_SFC_vs_phi(otto):
    fig, ax = plt.subplots()
    for cr in [8, 10, 12]:
        r = otto.sweep_phi(CR=cr)
        ax.plot(r['phi'], r['SFC'], 's-', label=f'CR = {cr}')
    ax.set_xlabel('Equivalence Ratio $\\phi$')
    ax.set_ylabel('SFC [g/kWh]')
    ax.set_title('Otto Cycle: Specific Fuel Consumption')
    ax.legend()
    _save(fig, 'otto_SFC_vs_phi.png')


def plot_otto_emissions_vs_phi(otto):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    r = otto.sweep_phi(CR=10)
    ax1.plot(r['phi'], np.array(r['CO']) * 1e6, 'o-', color='gray')
    ax1.set_xlabel('Equivalence Ratio $\\phi$')
    ax1.set_ylabel('CO [ppm]')
    ax1.set_title('Otto: CO Emissions')

    ax2.plot(r['phi'], np.array(r['NO']) * 1e6, 's-', color='red', label='NO')
    ax2.plot(r['phi'], np.array(r['NO2']) * 1e6, '^-', color='orange', label='NO$_2$')
    ax2.set_xlabel('Equivalence Ratio $\\phi$')
    ax2.set_ylabel('NOx [ppm]')
    ax2.set_title('Otto: NOx Emissions')
    ax2.legend()
    _save(fig, 'otto_emissions_vs_phi.png')


def plot_otto_work_and_temp(otto):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    r = otto.sweep_CR(phi=1.0)
    ax1.plot(r['CR'], np.array(r['w_net']) / 1e6, 'o-', color=OTTO_COLOR)
    ax1.set_xlabel('Compression Ratio')
    ax1.set_ylabel('Net Specific Work [MJ/kg]')
    ax1.set_title('Otto: Work Output vs CR')

    ax2.plot(r['CR'], r['T3'], 's-', color='red', label='$T_3$ (peak)')
    ax2.plot(r['CR'], r['T4'], '^-', color='orange', label='$T_4$ (exhaust)')
    ax2.set_xlabel('Compression Ratio')
    ax2.set_ylabel('Temperature [K]')
    ax2.set_title('Otto: Cycle Temperatures')
    ax2.legend()
    _save(fig, 'otto_work_temp.png')


def plot_brayton_eta_vs_PR(brayton):
    fig, ax = plt.subplots()
    for phi in [0.3, 0.4, 0.5]:
        r = brayton.sweep_PR(phi=phi)
        ax.plot(r['PR'], np.array(r['eta']) * 100, 'o-', label=f'$\\phi$ = {phi:.1f}')
    ax.set_xlabel('Pressure Ratio')
    ax.set_ylabel('Thermal Efficiency [%]')
    ax.set_title('Brayton Cycle: Efficiency vs Pressure Ratio')
    ax.legend()
    _save(fig, 'brayton_eta_vs_PR.png')


def plot_brayton_thrust_vs_PR(brayton):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for phi in [0.3, 0.4, 0.5]:
        r = brayton.sweep_PR(phi=phi)
        ax1.plot(r['PR'], r['F_specific'], 'o-', label=f'$\\phi$ = {phi:.1f}')
        ax2.plot(r['PR'], r['TSFC'], 's-', label=f'$\\phi$ = {phi:.1f}')
    ax1.set_xlabel('Pressure Ratio')
    ax1.set_ylabel('Specific Thrust [N/(kg/s)]')
    ax1.set_title('Brayton: Specific Thrust')
    ax1.legend()
    ax2.set_xlabel('Pressure Ratio')
    ax2.set_ylabel('TSFC [mg/(N·s)]')
    ax2.set_title('Brayton: Thrust-Specific Fuel Consumption')
    ax2.legend()
    _save(fig, 'brayton_thrust_TSFC.png')


def plot_brayton_TIT(brayton):
    fig, ax = plt.subplots()
    for pr in [6, 10, 15]:
        r = brayton.sweep_phi(PR=pr)
        ax.plot(r['phi'], r['T3'], 'o-', label=f'PR = {pr}')
    ax.set_xlabel('Equivalence Ratio $\\phi$')
    ax.set_ylabel('Turbine Inlet Temperature [K]')
    ax.set_title('Brayton: TIT vs Equivalence Ratio')
    ax.legend()
    _save(fig, 'brayton_TIT.png')


def plot_altitude_comparison(otto, brayton, CR=10, PR=10, phi_otto=1.0, phi_brayton=0.4):
    r_otto = otto.sweep_altitude(CR=CR, phi=phi_otto)
    r_bray = brayton.sweep_altitude(PR=PR, phi=phi_brayton)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(r_otto['alt'], np.array(r_otto['eta']) * 100, 'o-', color=OTTO_COLOR, label='Otto (CR=10)')
    axes[0].plot(r_bray['alt'], np.array(r_bray['eta']) * 100, 's-', color=BRAYTON_COLOR, label='Brayton (PR=10)')
    axes[0].set_xlabel('Altitude [m]')
    axes[0].set_ylabel('Thermal Efficiency [%]')
    axes[0].set_title('Efficiency vs Altitude')
    axes[0].legend()

    axes[1].plot(r_otto['alt'], np.array(r_otto['w_net']) / 1e6, 'o-', color=OTTO_COLOR, label='Otto')
    axes[1].plot(r_bray['alt'], np.array(r_bray['w_net']) / 1e6, 's-', color=BRAYTON_COLOR, label='Brayton')
    axes[1].set_xlabel('Altitude [m]')
    axes[1].set_ylabel('Net Specific Work [MJ/kg]')
    axes[1].set_title('Specific Work vs Altitude')
    axes[1].legend()

    atm = isa_table(r_otto['alt'])
    rho_ratio = atm['rho'] / atm['rho'][0]
    axes[2].plot(r_otto['alt'], rho_ratio * 100, 'D-', color='gray', linewidth=2)
    axes[2].set_xlabel('Altitude [m]')
    axes[2].set_ylabel('Air Density [% of sea level]')
    axes[2].set_title('Density-Driven Performance Loss')
    _save(fig, 'altitude_comparison.png')


def plot_mission_summary(otto, brayton):
    T_amb, P_amb, rho = isa(1500)
    r_otto = otto.run(T_amb, P_amb, CR=10, phi=1.0)
    r_bray = brayton.run(T_amb, P_amb, PR=10, phi=0.4)

    labels = ['Thermal\nEfficiency [%]', 'Peak Temp\n[K]', 'Exhaust Temp\n[K]']
    otto_vals = [r_otto['eta'] * 100, r_otto['T3'], r_otto['T4']]
    bray_vals = [r_bray['eta'] * 100, r_bray['T3'], r_bray['T4']]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, otto_vals, width, label='Otto (piston)',
                   color=OTTO_COLOR, alpha=0.85)
    bars2 = ax.bar(x + width / 2, bray_vals, width, label='Brayton (turbojet)',
                   color=BRAYTON_COLOR, alpha=0.85)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f'Cycle Comparison @ 1500 m altitude')
    ax.legend()
    _save(fig, 'mission_summary.png')


# ================================================================
# Main
# ================================================================

def run_all():
    RESULTS_DIR.mkdir(exist_ok=True)

    otto = OttoCycle(fuel='C3H8')
    brayton = BraytonCycle(fuel='c12h26')

    print('=== PRIMARY: Combustion Kinetics & Emissions ===')

    print('  Species evolution (Otto CV)...')
    plot_species_evolution_otto()

    print('  Species evolution (Brayton CP)...')
    plot_species_evolution_brayton()

    print('  CV vs CP kinetics comparison...')
    plot_cv_vs_cp_kinetics()

    print('  Ignition delay vs temperature...')
    plot_ignition_delay_temperature()

    print('  Ignition delay vs pressure...')
    plot_ignition_delay_pressure()

    print('  Ignition delay vs equivalence ratio...')
    plot_ignition_delay_phi()

    print('  NOx vs residence time...')
    plot_nox_residence_time()

    print('  Emissions vs peak temperature...')
    plot_emissions_vs_peak_temp()

    print('  Sensitivity analysis...')
    plot_sensitivity()

    print('\n=== PROPULSION ===')
    print('  Propulsive efficiency and range...')
    plot_propulsive_efficiency()

    print('\n=== SECONDARY: Thermodynamic Cycles ===')

    print('  Otto parametrics...')
    plot_otto_eta_vs_CR(otto)
    plot_otto_SFC_vs_phi(otto)
    plot_otto_emissions_vs_phi(otto)
    plot_otto_work_and_temp(otto)

    print('  Brayton parametrics...')
    plot_brayton_eta_vs_PR(brayton)
    plot_brayton_thrust_vs_PR(brayton)
    plot_brayton_TIT(brayton)

    print('  Comparison...')
    plot_altitude_comparison(otto, brayton)
    plot_mission_summary(otto, brayton)

    print(f'\nAll plots saved to {RESULTS_DIR}/')


if __name__ == '__main__':
    run_all()
