import cantera as ct
import numpy as np
from .constants import FUELS, EMISSIONS_GRI

TRACKED_SPECIES_GRI = ['C3H8', 'O2', 'CO', 'CO2', 'H2O', 'OH', 'H', 'NO', 'NO2', 'N2O', 'CH4']


def _make_gas(fuel='C3H8'):
    cfg = FUELS[fuel]
    if cfg['phase']:
        return ct.Solution(cfg['mechanism'], cfg['phase'])
    return ct.Solution(cfg['mechanism'])


def _find_ignition(T_hist, times):
    """Return ignition delay as time of max dT/dt."""
    dTdt = np.diff(T_hist) / np.diff(times)
    idx = np.argmax(dTdt)
    return times[idx], idx


def const_volume_kinetic(T_init, P_init, phi, fuel='C3H8',
                         t_end=0.01, n_points=1000):
    """
    Constant-volume reactor kinetics (Otto post-compression).
    Tracks full species evolution, temperature, and pressure.
    """
    gas = _make_gas(fuel)
    gas.TP = T_init, P_init
    gas.set_equivalence_ratio(phi, fuel, FUELS[fuel]['oxidizer'])

    reactor = ct.IdealGasReactor(gas, clone=True)
    sim = ct.ReactorNet([reactor])

    tracked = [sp for sp in TRACKED_SPECIES_GRI if sp in gas.species_names]

    times = np.linspace(0, t_end, n_points)
    T_hist = np.empty(n_points)
    P_hist = np.empty(n_points)
    species_hist = {sp: np.empty(n_points) for sp in tracked}

    for i, t in enumerate(times):
        sim.advance(t)
        T_hist[i] = reactor.T
        P_hist[i] = reactor.thermo.P
        for sp in tracked:
            species_hist[sp][i] = reactor.thermo[sp].X[0]

    tau_ign, ign_idx = _find_ignition(T_hist, times)

    return {
        'time': times,
        'T': T_hist,
        'P': P_hist,
        'species': species_hist,
        'tau_ign': tau_ign,
        'ign_idx': ign_idx,
    }


def const_pressure_kinetic(T_init, P_init, phi, fuel='C3H8',
                           t_end=0.01, n_points=1000):
    """
    Constant-pressure reactor kinetics (Brayton combustor).
    """
    gas = _make_gas(fuel)
    gas.TP = T_init, P_init
    gas.set_equivalence_ratio(phi, fuel, FUELS[fuel]['oxidizer'])

    reactor = ct.IdealGasConstPressureReactor(gas, clone=True)
    sim = ct.ReactorNet([reactor])

    tracked = [sp for sp in TRACKED_SPECIES_GRI if sp in gas.species_names]

    times = np.linspace(0, t_end, n_points)
    T_hist = np.empty(n_points)
    species_hist = {sp: np.empty(n_points) for sp in tracked}

    for i, t in enumerate(times):
        sim.advance(t)
        T_hist[i] = reactor.T
        for sp in tracked:
            species_hist[sp][i] = reactor.thermo[sp].X[0]

    tau_ign, ign_idx = _find_ignition(T_hist, times)

    return {
        'time': times,
        'T': T_hist,
        'P': P_init,
        'species': species_hist,
        'tau_ign': tau_ign,
        'ign_idx': ign_idx,
    }


def ignition_delay_sweep(T_range, P, phi, fuel='C3H8', reactor_type='CV',
                         t_end=0.1, n_points=2000):
    """
    Compute ignition delay time vs initial temperature.
    reactor_type: 'CV' (const volume / Otto) or 'CP' (const pressure / Brayton).
    """
    run_fn = const_volume_kinetic if reactor_type == 'CV' else const_pressure_kinetic
    tau = np.empty(len(T_range))
    T_peak = np.empty(len(T_range))

    for i, T in enumerate(T_range):
        r = run_fn(T, P, phi, fuel, t_end=t_end, n_points=n_points)
        tau[i] = r['tau_ign']
        T_peak[i] = np.max(r['T'])

    return {'T_init': np.array(T_range), 'tau_ign': tau, 'T_peak': T_peak}


def ignition_delay_pressure_sweep(T, P_range, phi, fuel='C3H8', reactor_type='CV',
                                  t_end=0.1, n_points=2000):
    """Compute ignition delay time vs initial pressure."""
    run_fn = const_volume_kinetic if reactor_type == 'CV' else const_pressure_kinetic
    tau = np.empty(len(P_range))

    for i, P in enumerate(P_range):
        r = run_fn(T, P, phi, fuel, t_end=t_end, n_points=n_points)
        tau[i] = r['tau_ign']

    return {'P_init': np.array(P_range), 'tau_ign': tau}


def sensitivity_analysis(T_init, P_init, phi, fuel='C3H8', n_top=15):
    """
    Brute-force sensitivity: compute ignition delay with each reaction rate
    multiplied by 2x, report the fractional change.
    """
    gas = _make_gas(fuel)
    gas.TP = T_init, P_init
    gas.set_equivalence_ratio(phi, fuel, FUELS[fuel]['oxidizer'])

    # Baseline ignition delay
    reactor = ct.IdealGasReactor(gas, clone=True)
    sim = ct.ReactorNet([reactor])
    sim.advance_to_steady_state()
    tau_base = sim.time

    n_reactions = gas.n_reactions
    sensitivities = np.zeros(n_reactions)
    reaction_names = []

    for j in range(n_reactions):
        gas_mod = _make_gas(fuel)
        gas_mod.TP = T_init, P_init
        gas_mod.set_equivalence_ratio(phi, fuel, FUELS[fuel]['oxidizer'])
        gas_mod.set_multiplier(2.0, j)

        r = ct.IdealGasReactor(gas_mod, clone=True)
        sim_mod = ct.ReactorNet([r])
        sim_mod.advance_to_steady_state()
        tau_mod = sim_mod.time

        sensitivities[j] = (tau_mod - tau_base) / tau_base
        reaction_names.append(gas.reaction(j).equation)

    # Select top inhibitors and top promoters separately
    n_each = n_top // 2
    pos_idx = np.argsort(sensitivities)[::-1][:n_each]  # largest positive (inhibitors)
    neg_idx = np.argsort(sensitivities)[:n_each]          # most negative (promoters)
    neg_idx = neg_idx[sensitivities[neg_idx] < 0]         # only actual promoters

    combined = np.concatenate([pos_idx, neg_idx])
    order = np.argsort(np.abs(sensitivities[combined]))[::-1]
    top_idx = combined[order]

    return {
        'reactions': [reaction_names[i] for i in top_idx],
        'sensitivity': sensitivities[top_idx],
        'tau_base': tau_base,
    }


def nox_vs_residence_time(T_init, P_init, phi, fuel='C3H8',
                          t_end=0.05, n_points=500):
    """
    Track NOx formation vs residence time after ignition.
    Uses constant-pressure reactor (typical of gas turbine combustor).
    """
    r = const_pressure_kinetic(T_init, P_init, phi, fuel, t_end, n_points)
    no = r['species'].get('NO', np.zeros(n_points))
    no2 = r['species'].get('NO2', np.zeros(n_points))
    nox_total = no + no2
    return {
        'time': r['time'],
        'T': r['T'],
        'NO': no,
        'NO2': no2,
        'NOx': nox_total,
    }


def emissions_vs_temperature(T_range, P, phi, fuel='C3H8', reactor_type='CV',
                             t_end=0.05, n_points=1000):
    """Equilibrium-like emissions at different initial temperatures."""
    run_fn = const_volume_kinetic if reactor_type == 'CV' else const_pressure_kinetic
    results = {'T_init': [], 'T_peak': [], 'CO': [], 'NO': [], 'NO2': [], 'CO2': []}

    for T in T_range:
        r = run_fn(T, P, phi, fuel, t_end=t_end, n_points=n_points)
        results['T_init'].append(T)
        results['T_peak'].append(np.max(r['T']))
        for sp in ['CO', 'NO', 'NO2', 'CO2']:
            results[sp].append(r['species'].get(sp, np.zeros(1))[-1])

    return {k: np.array(v) for k, v in results.items()}


# Backward-compatible wrapper
def otto_kinetic(T_compressed, P_compressed, phi, fuel='C3H8',
                 spark_dT=500.0, t_end=0.005, n_points=500):
    return const_volume_kinetic(T_compressed + spark_dT, P_compressed, phi,
                                fuel, t_end, n_points)
