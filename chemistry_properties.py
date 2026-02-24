"""
Created on 23/02/2026

@author: Prune
"""

from dataclasses import dataclass

@dataclass
class ChemistryProperties:
    c_0: float = 0.0 # input calcium concentration [mol/cm³]
    c_eq: float = 2*10**-6 # calcium equilibrium concentration [mol/cm³]  
    order_n: float = 4 # magnitude order of non-linearity reaction [-]
    D_lam: float = 10**-5 # laminar diffusion coefficient [cm²/s]
    k_1: float = 4*10**-11 # first order kinetic coefficient [mol/cm³]
    k_sw: float = 0.9 # ratio of moving order reaction one to order n [-]
    T: float = 10 # temperature [°C]
    rho_Ca: float = 2.7 # standard limestone density [g/cm³]=[kg/m³]

