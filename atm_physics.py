import numpy as np
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro, boltzmann_constant

def estimate_dynamic_viscosity(T: float) -> float:
    return 1.458e-6 * np.power(T, 1.5) / (T + 110.4)

def estimate_kinematic_viscosity(T: float, p: float) -> float:
    rho = p * molar_mass_air / (R_universal*T)
    return estimate_dynamic_viscosity(T) / rho

def mean_free_path(T: float, p: float) -> float:
    kin_visc = estimate_kinematic_viscosity(T,p)
    mass_air_molec = molar_mass_air / avogadro
    thermal_speed = thermal_speed(T,mass_air_molec)
    return 2.0 * kin_visc / thermal_speed

def thermal_speed(T: float, m: float) -> float:
    return np.sqrt(8.0 * boltzmann_constant * T / (np.pi * m))

def stokes_fall_speed(T,dyn_visc,radius,air_density,ice_density=997.0):
    return (2.0 * radius * radius * (ice_density - air_density) * g0 /
            (9.0 * dyn_visc))

def slip_correction(T: float, p: float, r: float) -> float:
    kn = mean_free_path(T,p) / r
    return slip_correction_kn(kn)

def slip_correction_kn(knudsen_number: float) -> float:
    A = 1.249
    B = 0.42
    C = 9.87
    return 1.0 + knudsen_number * (A + B * np.exp(-1.0 * C / knudsen_number))

def latent_heat_sublimation(T):
    #Ls0 = 2.834e6 # Ls at 273.15 K
    molar_mass_water_murphy = 18.015e-3 # Use their exact value for consistency
    exp_factor = T*T/(123.75*123.75)*-1
    return (46782.5 + 35.8925*T - 0.07414*T*T + 541.5*np.exp(exp_factor))/molar_mass_water_murphy