import cantera as ct
import numpy as np
from .constants import FUELS, EMISSIONS_GRI, EMISSIONS_DODECANE, PR_RANGE, PHI_BRAYTON_RANGE, ALT_RANGE, V_CRUISE
from .atmosphere import isa


class BraytonCycle:
    """Ideal Brayton (constant-pressure) cycle simulation for turbojet."""

    def __init__(self, fuel='c12h26'):
        cfg = FUELS[fuel]
        if cfg['phase']:
            self.gas = ct.Solution(cfg['mechanism'], cfg['phase'])
        else:
            self.gas = ct.Solution(cfg['mechanism'])
        self.fuel = fuel
        self.oxidizer = cfg['oxidizer']
        self.LHV = cfg['LHV']
        self._emission_species = (
            EMISSIONS_GRI if fuel == 'C3H8' else EMISSIONS_DODECANE
        )

    def run(self, T_amb, P_amb, PR, phi, V_flight=V_CRUISE):
        """
        Run one Brayton cycle (ideal turbojet).
        Returns dict with cycle states and performance metrics.
        """
        gas = self.gas

        # State 1: freestream / intake
        gas.TP = T_amb, P_amb
        gas.set_equivalence_ratio(phi, self.fuel, self.oxidizer)
        Y_fuel = gas[self.fuel].Y[0]
        h1 = gas.h
        s1 = gas.s
        T1, P1 = gas.T, gas.P

        # State 2: isentropic compression
        P2 = P_amb * PR
        gas.SP = s1, P2
        h2 = gas.h
        T2 = gas.T

        # State 3: constant-pressure combustion
        gas.equilibrate('HP')
        h3 = gas.h
        s3 = gas.s
        T3 = gas.T
        P3 = gas.P

        emissions = {}
        for sp in self._emission_species:
            if sp in gas.species_names:
                emissions[sp] = gas[sp].X[0]

        # State 4: isentropic expansion to ambient pressure
        gas.SP = s3, P_amb
        h4 = gas.h
        T4 = gas.T

        w_net = h1 - h4  # J/kg_mixture (negative of net work extracted)
        q_in = Y_fuel * self.LHV
        eta = w_net / q_in if q_in > 0 else 0.0

        # Nozzle exit velocity and thrust
        V_exit = np.sqrt(2.0 * w_net + V_flight**2) if w_net > 0 else 0.0
        F_specific = V_exit - V_flight  # N/(kg/s)
        TSFC = (Y_fuel / F_specific * 1e6) if F_specific > 0 else np.inf  # mg/(N·s)

        return {
            'T1': T1, 'P1': P1,
            'T2': T2, 'P2': P2,
            'T3': T3, 'P3': P3,
            'T4': T4,
            'w_net': w_net,
            'eta': eta,
            'V_exit': V_exit,
            'F_specific': F_specific,
            'TSFC': TSFC,
            'emissions': emissions,
            'Y_fuel': Y_fuel,
        }

    def sweep_PR(self, phi=0.4, T_amb=288.15, P_amb=101325.0, PR_range=None,
                 V_flight=V_CRUISE):
        if PR_range is None:
            PR_range = PR_RANGE
        keys = ['PR', 'eta', 'w_net', 'F_specific', 'TSFC', 'T3', 'T4', 'V_exit']
        results = {k: [] for k in keys}
        for sp in self._emission_species:
            results[sp] = []
        for pr in PR_range:
            r = self.run(T_amb, P_amb, pr, phi, V_flight)
            results['PR'].append(pr)
            for k in keys[1:]:
                results[k].append(r[k])
            for sp in self._emission_species:
                results[sp].append(r['emissions'].get(sp, 0.0))
        return {k: np.array(v) for k, v in results.items()}

    def sweep_phi(self, PR=10, T_amb=288.15, P_amb=101325.0, phi_range=None,
                  V_flight=V_CRUISE):
        if phi_range is None:
            phi_range = PHI_BRAYTON_RANGE
        keys = ['phi', 'eta', 'w_net', 'F_specific', 'TSFC', 'T3', 'T4']
        results = {k: [] for k in keys}
        for sp in self._emission_species:
            results[sp] = []
        for phi in phi_range:
            r = self.run(T_amb, P_amb, PR, phi, V_flight)
            results['phi'].append(phi)
            for k in keys[1:]:
                results[k].append(r[k])
            for sp in self._emission_species:
                results[sp].append(r['emissions'].get(sp, 0.0))
        return {k: np.array(v) for k, v in results.items()}

    def sweep_altitude(self, PR=10, phi=0.4, alt_range=None, V_flight=V_CRUISE):
        if alt_range is None:
            alt_range = ALT_RANGE
        keys = ['alt', 'eta', 'w_net', 'F_specific', 'TSFC', 'T4']
        results = {k: [] for k in keys}
        for alt in alt_range:
            T_amb, P_amb, rho = isa(alt)
            r = self.run(T_amb, P_amb, PR, phi, V_flight)
            results['alt'].append(alt)
            for k in keys[1:]:
                results[k].append(r[k])
        return {k: np.array(v) for k, v in results.items()}
