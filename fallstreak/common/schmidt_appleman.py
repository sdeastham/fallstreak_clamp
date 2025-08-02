import numpy as np
from .phys_constants import cp_air, molar_mass_air, molar_mass_water
from .atm_physics import p_sat_liq, dp_sat_liq_dT

def critical_temperature_delta(temperature: float, pressure: float, ambient_rhl: float, efficiency: float,
                               lower_heating_value: float, ei_h2o: float) -> float:
    return temperature - calculate_critical_temperature(pressure,efficiency,ambient_rhl,
                                                        ei_h2o,lower_heating_value)

def calculate_critical_temperature(pressure: float, efficiency: float, ambient_rhl: float,
                                   ei_h2o: float,lower_heating_value: float, skip_newton_for_tlm: bool=False):
    mixing_line_gradient = calculate_mixing_line_gradient(pressure, efficiency, ei_h2o, lower_heating_value)
    threshold_temperature = estimate_tlm(mixing_line_gradient) if skip_newton_for_tlm else newton_iter_tlm(mixing_line_gradient)
    return newton_iter_tlc(mixing_line_gradient, threshold_temperature, ambient_rhl)

def calculate_mixing_line_gradient(pressure: float, efficiency: float, ei_h2o: float, lower_heating_value: float) -> float:
    '''Calculate the mixing line gradient in H2O partial pressure (Pa) per K. Default values for cp and molar
    mass ratio are taken from Schumann (1996) Table 1.
    pressure -- ambient pressure in Pa
    efficiency -- engine efficiency, unitless. Typically 0.3-0.4
    ei_h2o -- water vapour emissions index for this fuel in kg H2O per kg fuel. 1.223 for kerosene.
    lower_heating_value -- lower heating value for this fuel in J/kg. 43.2e6 for kerosene.
    '''
    cp_exhaust = cp_air # J/kg/K
    molar_mass_ratio = molar_mass_water / molar_mass_air
    G = ei_h2o * pressure * cp_exhaust / (molar_mass_ratio * lower_heating_value * (1.0 - efficiency))
    return G

def estimate_tlm(mixing_line_gradient: float) -> float:
    '''Returns an approximation for T_lm (the liquid threshold temperature) in K 
    (see Gierens 2021, "Theory of Contrail Formation for Fuel Cells")
    mixing_line_gradient: Pa/K
    '''
    if mixing_line_gradient <= 2.0:
        log_G = np.log(mixing_line_gradient - 0.053)
        return 226.69 + 9.43 * log_G + 0.720 * log_G * log_G
    else:
        log_G = np.log(mixing_line_gradient)
        return 226.031 + 10.2249 * log_G + 0.335372 * log_G * log_G + 0.0642105 * log_G * log_G * log_G
    
def newton_iter_tlm(mixing_line_gradient: float) -> float:
    '''Use Newton-Raphsen iteration to refine the estimated value of T_lm
    mixing_line_gradient: Pa/K
    '''
    error_threshold = 1.0e-5
    # Initial guess
    temperature_threshold = estimate_tlm(mixing_line_gradient)
    # Estimate local gradient of saturation pressure with respect to temperature
    dp_sat_by_dT = dp_sat_liq_dT(temperature_threshold)
    signed_error = dp_sat_by_dT - mixing_line_gradient
    n_attempts = 0
    n_max = 500
    while np.abs(signed_error) > error_threshold:
        if n_attempts >= n_max:
            raise ValueError("Failed to converge while calculating threshold temperature.")
        # Finding the roots of the function f = (dp/dt - G) = f(T)
        error = dp_sat_by_dT - mixing_line_gradient
        error_derivative = estimate_d2p_sat_by_dTdTlm(temperature_threshold)
        # Refine estimated T
        temperature_threshold -= error/error_derivative
        # Update error
        dp_sat_by_dT = dp_sat_liq_dT(temperature_threshold)
        signed_error = dp_sat_by_dT - mixing_line_gradient
        n_attempts += 1
    return temperature_threshold

def newton_iter_tlc(mixing_line_gradient: float, threshold_temperature: float, relative_humidity: float) -> float:
    '''Use Newton-Raphsen iteration to refine the estimated value of T_lc
    mixing_line_gradient: Pa/K
    threshold_temperature: threshold temperature (T_lm from Gierens 2022), K
    relative_humidity: RH with respect to liquid, unitless
    '''
    error_threshold = 1.0e-5
    # Initial guess
    critical_temperature = estimate_tlc(threshold_temperature,mixing_line_gradient,relative_humidity)
    if relative_humidity <= 0.0 or relative_humidity >= 1.0:
        return critical_temperature
    
    p_sat = p_sat_liq(threshold_temperature)
    updated_temperature = threshold_temperature - (p_sat - relative_humidity*p_sat_liq(critical_temperature))/mixing_line_gradient
    
    n_attempts = 0
    n_max = 500
    while np.abs(critical_temperature - updated_temperature) > error_threshold:
        if n_attempts >= n_max:
            raise ValueError("Failed to converge while calculating critical temperature.")
        # Finding the roots of the function f = (dp/dt - G) = f(T)
        f = critical_temperature - updated_temperature
        f_prime = 1.0 + (relative_humidity/mixing_line_gradient) * dp_sat_liq_dT(critical_temperature)
        critical_temperature -= f/f_prime
        updated_temperature = threshold_temperature - (p_sat - relative_humidity*p_sat_liq(critical_temperature))/mixing_line_gradient
        n_attempts += 1
    return critical_temperature

def estimate_tlc(threshold_temperature: float, mixing_line_gradient: float, relative_humidity: float) -> float:
    '''Estimate the critical temperature, T_lc, in K. Notation is from Schumann (1996), using the
    estimation approach from Appendix 2 to provide a first guess. Updated to follow Schumann (2012).
    treshold_temperature -- liquid threshold temperature T_lm, K
    mixing_line_gradient: Pa/K
    relative_humidity: RH with respect to liquid, unitless
    '''
    dT = 1.0e-4
    p_sat = p_sat_liq(threshold_temperature)
    if relative_humidity <= 0.0:
        return threshold_temperature - (p_sat/mixing_line_gradient)
    p_sat_fraction = p_sat * relative_humidity
    d2p_sat_d2T = (p_sat_liq(threshold_temperature+dT) - 2.0*p_sat + 
                   p_sat_liq(threshold_temperature-dT)) / (dT*dT)
    # Second-order Taylor expansion around T_lm to find T_lc
    # Updated from Schumann (2012) to fix an error in Eq. 34
    common_factor = 1.0 / (relative_humidity * d2p_sat_d2T)
    a_factor = (1.0 - relative_humidity) * mixing_line_gradient * common_factor
    b_factor = (p_sat - p_sat_fraction) * common_factor
    offset_temperature = (-1.0 * a_factor) + np.sqrt(a_factor*a_factor + 2.0*b_factor)
    return threshold_temperature - offset_temperature
    

def estimate_d2p_sat_by_dTdTlm(T: float, dT: float=2.0e-2) -> float:
    return (dp_sat_liq_dT(T+(dT/2.0)) - dp_sat_liq_dT(T-(dT/2.0)))/dT