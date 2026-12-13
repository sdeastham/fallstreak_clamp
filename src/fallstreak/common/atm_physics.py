import numpy as np
from .phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro, boltzmann_constant, cp_air

def estimate_dynamic_viscosity(T: float) -> float:
    # Follows Sutherland (1863), yielding dynamic viscosity in kg/(m.s) for T in K
    # NB: kg/(m.s) is equivalent to Pa.s
    # Pa.s = N.s/m^2 = (kg.m/s^2).s/m^2 = kg/(m.s)
    return 1.458e-6 * np.power(T, 1.5) / (T + 110.4)

def estimate_kinematic_viscosity(T: float, p: float) -> float:
    rho = p * molar_mass_air / (R_universal*T)
    return estimate_dynamic_viscosity(T) / rho

def mean_free_path(T: float, p: float) -> float:
    kin_visc = estimate_kinematic_viscosity(T,p)
    mass_air_molec = molar_mass_air / avogadro
    speed = thermal_speed(T,mass_air_molec)
    return 2.0 * kin_visc / speed

def thermal_speed(T: float, m: float) -> float:
    return np.sqrt(8.0 * boltzmann_constant * T / (np.pi * m))

def calc_brunt_vaisala(T: float, lapse_rate: float, allow_negative: bool=False) -> float:
    # Calculate the Brunt-Vaisala frequency given the temperature, pressure and lapse rate at the emission point
    # T in K, lapse_rate in K/m (negative means decreasing with increasing altitude)
    # Returns N in 1/s
    # N^2 = (g/T) * (dT/dz + g/cp) << NB: g/cp = dry adiabatic lapse rate, so if the actual lapse rate is more negative than this the atmosphere is unstable and N^2 will be negative
    # cp = R_universal / molar_mass_air * gamma
    #gamma = 1.4 # Ratio of specific heats for air
    #cp = (R_universal / molar_mass_air) * (gamma / (gamma - 1.0))
    N_squared = (g0 / T) * (lapse_rate + g0 / cp_air)
    # print(f'Calculating Brunt-Vaisala frequency: T={T:.2f} K, lapse_rate={lapse_rate:.4f} K/m, N^2={N_squared:.6e} 1/s^2, DALR={-g0/cp:.4f} K/m, g0={g0:.2f} m/s^2, cp={cp:.2f} J/(kg.K)')
    assert allow_negative or N_squared >= 0.0, f'Unstable atmosphere: calculated Brunt-Vaisala frequency squared is negative (N2 = {N_squared}; lapse = {lapse_rate} vs { -g0 / cp }).'
    return np.sqrt(N_squared) if N_squared >= 0.0 else np.emath.sqrt(N_squared) # Use a complex sqrt to allow for negative values if allow_negative is True

# Saturation pressure formulations
c0s = -6024.5282
c1s = 24.7219
c2s = 0.010613868
c3s = -1.3198825E-5
c4s = -0.49382577
def p_sat_ice_sonntag(T: float) -> float:
    #return 100.0 * np.exp(-6024.5282 / T + 24.7219 + 0.010613868 * T - 1.3198825E-5 * T * T - 0.49382577 * np.log(T))
    return 100.0 * np.exp(c0s/T + c1s + c2s*T + c3s*T*T + c4s*np.log(T))

def dp_sat_ice_sonntag_dt(T: float) -> float:
    mult = (-1.0 * c0s/(T*T)) + (c4s/T) + c2s + 2.0*c3s*T
    return p_sat_ice(T) * mult

Aw = 611.2
c0w = 22.46
c1w = -22.46*273.15
c2w = 272.62-273.15
def p_sat_ice_wmo(T: float) -> float:
    # WMO, 2008
    # K -> Pa
    # Reproduced in the 2023 edition of Guide to Instruments and Methods of Observation volume 1, annex 4B
    # https://library.wmo.int/records/item/68695-guide-to-instruments-and-methods-of-observation?language_id=13&back=&offset=
    # Permalink: https://library.wmo.int/idurl/4/68695
    # WMO recommends that this should not be used below -60 C; agreement is good with Goff-Gratch down to about 150 K,
    # but error relative to Sonntag exceeds 1% at 186.6 K. This is about the limit of temperatures at 50 hPa in the
    # Antarctic polar vortex, so will assume we can go ahead with the WMO formulation for now
    #return 611.2 * np.exp(22.46 * (T-273.15)/((272.62 - 273.15) + T))
    return Aw * np.exp((c0w*T + c1w)/(c2w + T)) # Verified

def dp_sat_ice_wmo_dt(T: float) -> float:
    B = (c0w * T + c1w)/(c2w + T)
    return (Aw/(c2w + T)) * (c0w - B) * np.exp(B) # Verified versus numerical solution - agreed to within 1e-8%

def p_sat_ice_gg(T: float) -> float:
    # K -> Pa
    # Goff-Gratch equation, 1984
    return 100.0 * np.power(10.0,(-9.09718*(273.16/T - 1)-3.56654*np.log10(273.16/ T)
                   + 0.876793*(1 - T/ 273.16)
                   + np.log10(6.1071)))

# Define default choices
def p_sat_ice(T: float) -> float:
    # K -> Pa
    return p_sat_ice_wmo(T)

def dp_sat_ice_dt(T: float) -> float:
    return dp_sat_ice_wmo_dt(T)

# Liquid saturation temperatures
A_l = 611.2
B_l = 17.62
C_l = 243.12
D_l = -273.15
wmo_liq_A = A_l
wmo_liq_B = B_l
wmo_liq_D = B_l * D_l
wmo_liq_C = C_l + D_l
def p_sat_liq_wmo(T: float) -> float:
    '''Estimate saturation pressure in Pa (WMO, 2024). Adapted to be in K.
    T -- temperature in K
    '''
    return wmo_liq_A * np.exp(((wmo_liq_B * T + wmo_liq_D)  / (T + wmo_liq_C)))

dpldT_prefactor = (wmo_liq_B*wmo_liq_C - wmo_liq_D)
def dp_sat_liq_wmo_dT(T: float) -> float:
    '''Derivative of the WMO liquid saturation pressure equation.
    '''
    CT = wmo_liq_C+T
    return p_sat_liq_wmo(T) * dpldT_prefactor / (CT*CT)

def p_sat_liq_sonntag(T: float) -> float:
    '''Estimate saturation pressure in Pa (Sonntag, 1994).
    T -- temperature in K
    '''
    return (100.0 * np.exp(-6096.9385 / T
                                 + 16.635794 - 0.02711193 * T
                                 + 1.673952e-5 * T * T
                                 + 2.433502 * np.log(T)))

# Define default choices
def p_sat_liq(T: float) -> float:
    return p_sat_liq_wmo(T)
def dp_sat_liq_dT(T: float) -> float:
    return dp_sat_liq_wmo_dT(T)

def latent_heat_sublimation(T):
    #Ls0 = 2.834e6 # Ls at 273.15 K
    molar_mass_water_murphy = 18.015e-3 # Use their exact value for consistency
    exp_factor = T*T/(123.75*123.75)*-1
    return (46782.5 + 35.8925*T - 0.07414*T*T + 541.5*np.exp(exp_factor))/molar_mass_water_murphy

# Fall speed formulations
def stokes_fall_speed(T,dyn_visc,radius,air_density,ice_density=997.0):
    return (2.0 * radius * radius * (ice_density - air_density) * g0 /
            (9.0 * dyn_visc))

def heymsfield_fall_speed(T,dyn_visc,mass,max_radius,air_density,area_ratio,delta_0=8.0,C_0=0.35):
    # Taken from Heymsfield and Westbrook (2010), Eqs. 9-11
    # DOI: https://doi.org/10.1175/2010JAS3379.1
    # max_radius is D_max / 2, where D_max is the maximum dimension of the particle's
    # projection normal to the direction of fall.
    # area_ratio is A_r = A_proj / ((pi/4) * D_max^2) in (0, 1] (equals 1.0 for a sphere).
    best_number = air_density * 8.0 * mass * g0 / (dyn_visc * dyn_visc * np.pi * np.sqrt(area_ratio))
    re_factor = np.sqrt(1.0 + (4.0 * np.sqrt(best_number)/(delta_0*delta_0*np.sqrt(C_0)))) - 1.0
    reynolds_number = (delta_0*delta_0/4.0) * re_factor * re_factor
    denom = air_density * 2.0 * max_radius
    return np.divide(dyn_visc * reynolds_number, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0.0)

def slip_correction(T: float, p: float, r: float) -> float:
    kn = mean_free_path(T,p) / r
    return slip_correction_kn(kn)

def slip_correction_kn(knudsen_number: float) -> float:
    A = 1.249
    B = 0.42
    C = 9.87
    return 1.0 + knudsen_number * (A + B * np.exp(-1.0 * C / knudsen_number))

__hydro_const = (R_universal/molar_mass_air)/g0
def hydrostatic_delta_z(lapse,T,p_ref,p_targ):
    # Given a lapse rate, calculates the distance from the reference point to the given pressure
    # Lapse rate is in K/m. If the target pressure is greater than the reference pressure the
    # result will be positive. NB: The "reference" pressure here means the pressure given at the
    # mid-point of the cell, and is NOT the simulation reference pressure.
    # Units are K/m, K, Pa, Pa (strictly for pressure we only care about ratio - units unimportant)
    if (np.abs(lapse)<1.0e-10):
        # Solution in the limit dT/dz --> 0.0
        return -1.0*T*__hydro_const*np.log(p_ref/p_targ)
    else:
        return (T/lapse)*(1.0 - np.power(p_ref/p_targ,lapse*__hydro_const))

def dz_to_p(lapse,T_ref,p_ref,dz):
    # Lapse: dT/dz, -ve means decreasing with increasing altitude
    # T_ref: reference temperature, Kelvin
    # p_ref: reference pressure, units unimportant
    # dz: distance above the reference pressure, meters
    # returns pressure at dz meters above p_ref in the same units as p_ref
    if np.abs(lapse) < 1.0e-10:
        return p_ref * np.exp(-1.0 * g0 * molar_mass_air * dz / (R_universal * T_ref))
    else:
        return p_ref * np.power(1.0 + (lapse * dz / T_ref),
                                        -1.0 * molar_mass_air * g0 /
                                        (R_universal * lapse))