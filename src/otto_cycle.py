import cantera as ct
import numpy as np
from .constants import FUELS, EMISSIONS_GRI, CR_RANGE, PHI_OTTO_RANGE, ALT_RANGE
from .atmosphere import isa


class OttoCycle:
    """Ideal Otto (constant-volume) cycle simulation using Cantera."""

    def __init__(self, fuel='C3H8'):
        cfg = FUELS[fuel]
        if cfg['phase']:
            self.gas = ct.Solution(cfg['mechanism'], cfg['phase'])
        else:
            self.gas = ct.Solution(cfg['mechanism'])
        self.fuel = fuel
        self.oxidizer = cfg['oxidizer']
        self.LHV = cfg['LHV']

    def run(self, T_amb, P_amb, CR, phi):
        """
        Run one Otto cycle.
        Returns dict with cycle states and performance metrics.
        """
        gas = self.gas

        # State 1: intake
        gas.TP = T_amb, P_amb
        gas.set_equivalence_ratio(phi, self.fuel, self.oxidizer)
        Y_fuel = gas[self.fuel].Y[0]
        u1 = gas.u
        v1 = gas.v
        s1 = gas.s
        T1, P1 = gas.T, gas.P

        # State 2: isentropic compression
        v2 = v1 / CR
        gas.SV = s1, v2
        u2 = gas.u
        T2, P2 = gas.T, gas.P

        # State 3: constant-volume combustion (equilibrium)
        gas.equilibrate('UV')
        u3 = gas.u
        s3 = gas.s
        T3, P3 = gas.T, gas.P

        emissions = {}
        for sp in EMISSIONS_GRI:
            if sp in gas.species_names:
                emissions[sp] = gas[sp].X[0]

        # State 4: isentropic expansion
        gas.SV = s3, v1
        u4 = gas.u
        T4, P4 = gas.T, gas.P

        w_net = u1 - u4  # J/kg_mixture
        q_in = Y_fuel * self.LHV
        eta = w_net / q_in if q_in > 0 else 0.0
        SFC = (Y_fuel / w_net) * 3.6e9 if w_net > 0 else np.inf  # g/kWh

        return {
            'T1': T1, 'P1': P1,
            'T2': T2, 'P2': P2,
            'T3': T3, 'P3': P3,
            'T4': T4, 'P4': P4,
            'w_net': w_net,
            'eta': eta,
            'SFC': SFC,
            'emissions': emissions,
            'Y_fuel': Y_fuel,
        }

    def sweep_CR(self, phi=1.0, T_amb=288.15, P_amb=101325.0, CR_range=None):
        if CR_range is None:
            CR_range = CR_RANGE
        results = {k: [] for k in ['CR', 'eta', 'w_net', 'SFC', 'T3', 'T4', 'P3']}
        for sp in EMISSIONS_GRI:
            results[sp] = []
        for cr in CR_range:
            r = self.run(T_amb, P_amb, cr, phi)
            results['CR'].append(cr)
            results['eta'].append(r['eta'])
            results['w_net'].append(r['w_net'])
            results['SFC'].append(r['SFC'])
            results['T3'].append(r['T3'])
            results['T4'].append(r['T4'])
            results['P3'].append(r['P3'])
            for sp in EMISSIONS_GRI:
                results[sp].append(r['emissions'].get(sp, 0.0))
        return {k: np.array(v) for k, v in results.items()}

    def sweep_phi(self, CR=10, T_amb=288.15, P_amb=101325.0, phi_range=None):
        if phi_range is None:
            phi_range = PHI_OTTO_RANGE
        results = {k: [] for k in ['phi', 'eta', 'w_net', 'SFC', 'T3', 'T4']}
        for sp in EMISSIONS_GRI:
            results[sp] = []
        for phi in phi_range:
            r = self.run(T_amb, P_amb, CR, phi)
            results['phi'].append(phi)
            results['eta'].append(r['eta'])
            results['w_net'].append(r['w_net'])
            results['SFC'].append(r['SFC'])
            results['T3'].append(r['T3'])
            results['T4'].append(r['T4'])
            for sp in EMISSIONS_GRI:
                results[sp].append(r['emissions'].get(sp, 0.0))
        return {k: np.array(v) for k, v in results.items()}

    def sweep_altitude(self, CR=10, phi=1.0, alt_range=None):
        if alt_range is None:
            alt_range = ALT_RANGE
        results = {k: [] for k in ['alt', 'eta', 'w_net', 'SFC', 'T3', 'T4']}
        for alt in alt_range:
            T_amb, P_amb, _ = isa(alt)
            r = self.run(T_amb, P_amb, CR, phi)
            results['alt'].append(alt)
            results['eta'].append(r['eta'])
            results['w_net'].append(r['w_net'])
            results['SFC'].append(r['SFC'])
            results['T3'].append(r['T3'])
            results['T4'].append(r['T4'])
        return {k: np.array(v) for k, v in results.items()}
