import numpy as np

# ISA atmosphere
T0_ISA = 288.15        # K
P0_ISA = 101325.0      # Pa
LAPSE_RATE = 0.0065    # K/m
g = 9.80665            # m/s^2
R_AIR = 287.058        # J/(kg·K)

# Mission
V_CRUISE = 700.0 / 3.6  # m/s (700 km/h)
ALT_MAX = 3000.0         # m

FUELS = {
    'C3H8': {
        'mechanism': 'gri30.yaml',
        'phase': None,
        'LHV': 46.35e6,       # J/kg
        'oxidizer': 'O2:1, N2:3.76',
        'label': 'Propane (avgas surrogate)',
    },
    'c12h26': {
        'mechanism': 'nDodecane_Reitz.yaml',
        'phase': 'nDodecane_IG',
        'LHV': 44.1e6,
        'oxidizer': 'o2:1, n2:3.76',
        'label': 'n-Dodecane (Jet-A surrogate)',
    },
}

# Default parameter ranges
CR_RANGE = np.arange(6, 16, 1, dtype=float)
PR_RANGE = np.arange(4, 21, 1, dtype=float)
PHI_OTTO_RANGE = np.arange(0.6, 1.41, 0.1)
PHI_BRAYTON_RANGE = np.arange(0.2, 0.61, 0.05)
ALT_RANGE = np.arange(0, 3500, 500, dtype=float)

EMISSIONS_GRI = ['CO', 'NO', 'NO2', 'N2O']
EMISSIONS_DODECANE = ['co', 'co2', 'h2o']
