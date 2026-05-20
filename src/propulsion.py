import numpy as np
from .constants import V_CRUISE
from .atmosphere import isa


def helical_tip_mach(Ma_flight, tip_speed_ratio):
    """Helical tip Mach: Ma_tip = Ma_flight * sqrt(1 + TSR^2)."""
    return Ma_flight * np.sqrt(1.0 + tip_speed_ratio**2)


def propeller_efficiency(Ma, tip_speed_ratio=1.2):
    """
    Propeller efficiency including helical tip Mach number effect.

    The blade tip velocity combines flight and rotational components:
      Ma_tip = Ma_flight * sqrt(1 + TSR^2)
    where TSR = V_tip_rotational / V_flight.

    Typical TSR: 1.0-1.5 for cruise propellers.
    Higher TSR (conventional) → earlier compressibility losses.
    Lower TSR (high-speed, large diameter) → delayed onset.

    Compressibility model based on NACA high-speed propeller data:
    drag divergence at Ma_tip ~ 0.85, critical at Ma_tip ~ 1.0.
    """
    Ma = np.asarray(Ma, dtype=float)
    Ma_tip = helical_tip_mach(Ma, tip_speed_ratio)

    eta_max = 0.85
    Ma_dd = 0.85
    Ma_crit = 1.0

    x = np.clip((Ma_tip - Ma_dd) / (Ma_crit - Ma_dd), 0.0, 1.0)
    degradation = 1.0 - x**2
    # Residual efficiency even at transonic tip (swept blades, ~5%)
    eta = eta_max * (degradation * 0.95 + 0.05)
    eta = np.where(Ma_tip < Ma_dd, eta_max, eta)
    eta = np.where(Ma_tip > Ma_crit + 0.1, 0.0, eta)

    return eta


def turbojet_propulsive_efficiency(V_flight, V_exit):
    """Froude propulsive efficiency: eta = 2V / (V + V_exit)."""
    return 2.0 * V_flight / (V_flight + V_exit)


def overall_efficiency(eta_thermal, eta_propulsive):
    return eta_thermal * eta_propulsive


def breguet_range(eta_overall, LHV, LD_ratio, fuel_fraction):
    """
    Breguet range equation.
    R = (eta_overall / g) * LHV * (L/D) * ln(1 / (1 - fuel_fraction))
    """
    g = 9.80665
    return (eta_overall / g) * LHV * LD_ratio * np.log(1.0 / (1.0 - fuel_fraction))


def speed_of_sound(T):
    """Speed of sound in air at temperature T [K]."""
    gamma = 1.4
    R = 287.058
    return np.sqrt(gamma * R * T)


def mission_comparison(alt=1500.0, LD_ratio=12.0, fuel_fraction=0.3):
    """
    Compare piston vs turbojet at given mission conditions.
    Returns dict with all computed parameters.
    """
    T_amb, P_amb, rho = isa(alt)
    a = speed_of_sound(T_amb)

    Ma_range = np.linspace(0.1, 0.75, 100)
    V_range = Ma_range * a

    # Piston + propeller
    eta_th_piston = 0.43
    eta_prop = propeller_efficiency(Ma_range)
    eta_overall_piston = overall_efficiency(eta_th_piston, eta_prop)

    # Turbojet (V_exit from our Brayton simulation ~1035 m/s at PR=10, phi=0.4)
    V_exit = 1035.0
    eta_th_jet = 0.45
    eta_prop_jet = turbojet_propulsive_efficiency(V_range, V_exit)
    eta_overall_jet = overall_efficiency(eta_th_jet, eta_prop_jet)

    # Breguet range
    LHV_avgas = 44.65e6
    LHV_jetA = 43.0e6
    range_piston = breguet_range(eta_overall_piston, LHV_avgas, LD_ratio, fuel_fraction)
    range_jet = breguet_range(eta_overall_jet, LHV_jetA, LD_ratio, fuel_fraction)

    # Values at cruise
    Ma_cruise = V_CRUISE / a
    eta_prop_cruise = propeller_efficiency(Ma_cruise)
    eta_prop_jet_cruise = turbojet_propulsive_efficiency(V_CRUISE, V_exit)

    return {
        'Ma': Ma_range,
        'V': V_range,
        'eta_prop_piston': eta_prop,
        'eta_prop_jet': eta_prop_jet,
        'eta_overall_piston': eta_overall_piston,
        'eta_overall_jet': eta_overall_jet,
        'range_piston': range_piston / 1e3,  # km
        'range_jet': range_jet / 1e3,
        'Ma_cruise': Ma_cruise,
        'cruise': {
            'eta_prop_piston': float(eta_prop_cruise),
            'eta_prop_jet': float(eta_prop_jet_cruise),
            'eta_overall_piston': float(eta_th_piston * eta_prop_cruise),
            'eta_overall_jet': float(eta_th_jet * eta_prop_jet_cruise),
            'range_piston_km': float(breguet_range(
                eta_th_piston * eta_prop_cruise, LHV_avgas, LD_ratio, fuel_fraction) / 1e3),
            'range_jet_km': float(breguet_range(
                eta_th_jet * eta_prop_jet_cruise, LHV_jetA, LD_ratio, fuel_fraction) / 1e3),
        }
    }
