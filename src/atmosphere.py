import numpy as np
from .constants import T0_ISA, P0_ISA, LAPSE_RATE, g, R_AIR


def isa(altitude_m):
    """ISA atmosphere model. Returns (T [K], P [Pa], rho [kg/m^3])."""
    T = T0_ISA - LAPSE_RATE * altitude_m
    P = P0_ISA * (T / T0_ISA) ** (g / (R_AIR * LAPSE_RATE))
    rho = P / (R_AIR * T)
    return T, P, rho


def isa_table(altitudes=None):
    """Return dict of arrays {alt, T, P, rho} for given altitudes."""
    if altitudes is None:
        altitudes = np.arange(0, 3500, 500)
    T = np.empty_like(altitudes, dtype=float)
    P = np.empty_like(altitudes, dtype=float)
    rho = np.empty_like(altitudes, dtype=float)
    for i, alt in enumerate(altitudes):
        T[i], P[i], rho[i] = isa(alt)
    return {'alt': altitudes, 'T': T, 'P': P, 'rho': rho}
