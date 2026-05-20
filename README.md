# Combustion Kinetics in Constant-Volume and Constant-Pressure Reactors
### A Comparative Study for UAV Propulsion Applications

> **Course:** Metody Komputerowe w Spalaniu (MKWS) - Warsaw University of Technology, Faculty of Power and Aeronautical Engineering  
> **Author:** Jakub Maliszewski  
> **Year:** 2025

---

## Motivation

A fixed-wing UAV cruising at **700 km/h** (Ma ~ 0.58) at up to **3 km altitude** needs a propulsion system. But which one - a piston engine or a turbojet? These two engine types burn fuel in fundamentally different ways: constant-volume (Otto) vs. constant-pressure (Brayton). This project uses detailed chemical kinetics simulations to understand how that difference affects ignition, emissions, and overall performance.

## What This Project Does

Using **Cantera 3.2.0** with the **GRI-Mech 3.0** mechanism (53 species, 325 reactions), we simulate and compare:

| Analysis | Key Finding |
|----------|------------|
| **Species evolution** | CV combustion reaches 3093 K peak; CP at lean conditions only 1995 K |
| **CV vs CP (same conditions)** | CV produces 57% more NO and 34% more CO than CP at identical T, P, phi |
| **Ignition delay vs T** | Arrhenius behavior spanning 3 orders of magnitude (900-1600 K) |
| **Ignition delay vs P** | Power law tau ~ P^(-0.77), consistent with bimolecular kinetics |
| **Sensitivity analysis** | CH2O + H <=> H2 + HCO is the most influential reaction (2078% effect) |
| **NOx kinetics** | Thermal NOx negligible below 1500 K; reaches 12000 ppm at 1500 K after 50 ms |
| **CO-NOx tradeoff** | Classic tradeoff confirmed: NO peaks at phi ~ 0.8 |
| **Propulsive efficiency** | Helical tip Mach model shows conventional propellers fail at Ma > 0.55 |

## Selected Results

### Combustion Kinetics: CV vs CP at Identical Conditions

<img src="results/cv_vs_cp_kinetics.png" width="100%">

*Constant-volume combustion reaches higher peak temperatures due to pressure buildup, producing more CO and NOx.*

### Ignition Delay - Arrhenius Plot

<img src="results/ignition_delay_temperature.png" width="60%">

### Sensitivity Analysis - Top Reactions

<img src="results/sensitivity_analysis.png" width="80%">

*Brute-force sensitivity: each of 325 reactions doubled individually. Red = promotes ignition, Blue = inhibits.*

### NOx Formation Kinetics

<img src="results/nox_residence_time.png" width="100%">

*Thermal NOx is strongly coupled to both temperature and residence time - the key design constraint for gas turbine combustors.*

### Propulsion Comparison

<img src="results/propulsion_comparison.png" width="100%">

*At 700 km/h, a conventional propeller hits transonic tip conditions (Ma_tip = 0.95) and fails. The turbojet, despite poor Froude efficiency, is the only viable option.*

## Conclusion

At Ma ~ 0.58, neither engine is thermodynamically optimal. A turboprop would be ideal - but for a UAV, small turbojets are readily available off-the-shelf while high-speed propellers are not. **The turbojet wins on practicality**, with lean combustion (phi = 0.3-0.5) providing low emissions as a bonus.

## Quick Start

```bash
pip install cantera numpy matplotlib jupyter

# Generate all plots
python -m src.analysis

# Or explore interactively
jupyter notebook notebooks/simulation_results.ipynb
```

## Project Structure

```
src/
    constants.py        Fuel properties, mission parameters, ISA constants
    atmosphere.py       International Standard Atmosphere model
    otto_cycle.py       Otto (constant-volume) thermodynamic cycle
    brayton_cycle.py    Brayton (constant-pressure) thermodynamic cycle
    emissions.py        Kinetic reactors, ignition delay sweeps, sensitivity
    propulsion.py       Propulsive efficiency, helical tip Mach, Breguet range
    analysis.py         All plotting functions and orchestration

notebooks/
    simulation_results.ipynb    Full analysis with inline results

report/
    main.tex            LaTeX source (16 pages)
    main.pdf            Compiled report

results/
    *.png               20 generated figures
```

## Tools & References

- [Cantera 3.2.0](https://cantera.org) - chemical kinetics, thermodynamics, transport
- [GRI-Mech 3.0](http://combustion.berkeley.edu/gri-mech/) - 53 species, 325 reactions
- nDodecane_Reitz mechanism - 100 species, 553 reactions (Jet-A surrogate)

---

*Warsaw University of Technology - MKWS 2025*
