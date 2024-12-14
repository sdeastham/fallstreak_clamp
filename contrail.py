#!/usr/bin/env python3

import numpy as np
import os

air_molar_mass = 28.97e-3
water_molar_mass = 18.0e-3
universal_gas_constant = 8.314
g0 = 9.81

# Useful!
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
    # Reproduced in the 2023 edition of Guide to Instruments and Methods of Observation volume 1, annex 4B
    # https://library.wmo.int/records/item/68695-guide-to-instruments-and-methods-of-observation?language_id=13&back=&offset=
    # WMO recommends that this should not be used below -60 C; agreement is good with Goff-Gratch down to about 150 K,
    # but error relative to Sonntag exceeds 1% at 186.6 K. This is about the limit of temperatures at 50 hPa in the
    # Antarctic polar vortex, so will assume we can go ahead with the WMO formulation for now
    #return 611.2 * np.exp(22.46 * (T-273.15)/((272.62 - 273.15) + T))
    return Aw * np.exp((c0w*T + c1w)/(c2w + T)) # Verified

def dp_sat_ice_wmo_dt(T: float) -> float:
    B = (c0w * T + c1w)/(c2w + T)
    return (Aw/(c2w + T)) * (c0w - B) * np.exp(B) # Verified versus numerical solution - agreed to within 1e-8%

def p_sat_ice_gg(T: float) -> float:
    # Goff-Gratch equation, 1984
    return 100.0 * np.power(10.0,(-9.09718*(273.16/T - 1)-3.56654*np.log10(273.16/ T)
                   + 0.876793*(1 - T/ 273.16)
                   + np.log10(6.1071)))

def p_sat_ice(T: float) -> float:
    return p_sat_ice_wmo(T)

def dp_sat_ice_dt(T: float) -> float:
    return dp_sat_ice_wmo_dt(T)

c0l = -6096.9385
c1l = 16.635794
c2l = -0.02711193
c3l = 1.673952e-5
c4l = 2.433502
def p_sat_liq(T: float) -> float:
    #return 100.0 * np.exp(-6096.9385 / T + 16.635794 - 0.02711193 * T + 1.673952e-5 * T * T + 2.433502 * np.log(T))
    return 100.0 * np.exp(c0l/T + c1l + c2l*T + c3l*T*T + c4l*np.log(T))

def dp_sat_liq_dt(T: float) -> float:
    mult = (-1.0 * c0l/(T*T)) + (c4l/T) + c2l + 2.0*c3l*T
    return p_sat_liq(T) * mult

def estimate_dynamic_viscosity(T: float) -> float:
     return 1.458e-6 * np.power(T, 1.5) / (T + 110.4)

def calculate_air_density(T: float, p: float) -> float:
     return p * air_molar_mass / (T * universal_gas_constant)

class fall_simulator:
    ice_density = 917.0 # kg/m3
    
    def __init__(self,rh_i=1.2,temperature=216.65,pressure=22632.1,dynamic_viscosity=None,engine_number_ei=1.0e14,
                 fuel_kg_per_second=1.0,true_air_speed=250.0,dz_boundary=0.1,wind_shear=1.0e-3,ei_h2o=1.25,
                 initial_depth=100,initial_width=10,air_density=None,layer_depth=1.0,rh_i_below=0.6):
        if dynamic_viscosity is None:
            # 1.43226e-5 in the example
            dynamic_viscosity = estimate_dynamic_viscosity(temperature)
        if air_density is None:
            # 0.3639 in the example
            air_density = calculate_air_density(temperature,pressure)
        # Default values reflect ISA at 11 km
        self.temperature = temperature # K
        self.air_density = air_density # kg/m3
        self.pressure = pressure # Pa
        self.dynamic_viscosity = dynamic_viscosity # Pa.s --> kh/(m.s)
        self.dz_boundary = dz_boundary
        self.engine_number_ei = engine_number_ei
        self.fuel_kg_per_second = fuel_kg_per_second # From all engines combined
        self.true_air_speed = true_air_speed # m/s
        self.kg_per_meter = self.fuel_kg_per_second / self.true_air_speed
        # width: 0,0 is the upper left limit of the contrail initialization
        self.initial_width = initial_width # m
        self.initial_depth = initial_depth # m
        self.initial_area = self.initial_width * self.initial_depth # meters squared
        self.particles_per_second = self.engine_number_ei * self.fuel_kg_per_second
        self.initial_number_density = self.particles_per_second / self.initial_area
        self.particle_number_density = self.initial_number_density * 1.0e-3 # Assume rapid dilution
        self.rel_humidity_over_ice = rh_i
        self.wind_shear = wind_shear # 0.001 to 0.01 s-1 typical (Schumann 2012)
        self.ei_h2o = ei_h2o # kg H2O per kg fuel
        self.nonissl_rel_humidity_over_ice = rh_i_below
        self.layer_depth = 1.0e3 * layer_depth

        # Calculate derived quantities
        self.p_sat = p_sat_ice(temperature)
        self.molar_conversion = 28.97/18.0
        self.saturation_specific_humidity = self.p_sat / (self.pressure * self.molar_conversion)
        self.specific_humidity = self.saturation_specific_humidity * self.rel_humidity_over_ice
        #r_init = 1.0e-9 # 1 nm
        #initial_mass = (4.0/3.0) * np.pi * ice_density * r_init * r_init * r_init # kg
        self.fuel_water_per_second = self.fuel_kg_per_second * self.ei_h2o
        self.ambient_water_per_second = self.true_air_speed * self.initial_area * self.air_density * (self.specific_humidity - self.saturation_specific_humidity)
        self.water_per_second = self.fuel_water_per_second + self.ambient_water_per_second
        self.initial_mass = (self.water_per_second / self.particles_per_second)
        self.r_init = np.power(3.0 * self.initial_mass / (4.0 * self.ice_density * np.pi),1.0/3.0)
        self.dzdt_r2 = self.calc_dzdt_r2(self.ice_density,self.air_density,self.dynamic_viscosity)
        self.dmdz = self.air_density * (self.specific_humidity - self.saturation_specific_humidity) / (self.dz_boundary * self.particle_number_density)
        
        # This version is derived by integrating dz/dt after specifying it as a function of m
        # Constant "D" (units checked: correct)
        #dzdt_r2 = 2.0 * g0 * (ice_density - air_density) / (9.0 * dynamic_viscosity)

        # Constant "E"
        self.Cdmdz = 3.0 * self.air_density * (self.specific_humidity - self.saturation_specific_humidity) / (4.0 * np.pi * self.ice_density * self.dz_boundary * self.particle_number_density)
        # Constant "F"
        #r_init_cubed = 3.0 * initial_mass / (4.0 * np.pi * ice_density)
        self.r_init_cubed = self.r_init * self.r_init * self.r_init # Since we are defining it anyway...
        
        self.factor_A1 = self.dzdt_r2 #2.0 * g0 * (ice_density - air_density) / (9.0 * dynamic_viscosity)
        self.factor_A2 = np.power(self.dmdz * 3.0 / (4.0 * np.pi * self.ice_density),2.0/3.0)
        self.factor_A = self.factor_A1 * self.factor_A2
        self.factor_B = self.initial_mass / self.dmdz
        self.factor_C1 = 3.0 * np.power(self.factor_B,1.0/3.0)
    
    @staticmethod
    def calc_dzdt_r2(ice_density=917.0,air_density=0.3639,dynamic_viscosity=1.43226e-5):
        return 2.0 * g0 * (ice_density - air_density) / (9.0 * dynamic_viscosity)
    
    @staticmethod
    def calc_fallspeed(radius):
        return radius * radius * fall_simulator.calc_dzdt_r2
    
    def dzdt(self,radius):
        return radius * radius * self.dzdt_r2
    
    def analytical_z_alternative(self,t):
        time_term = t * self.dzdt_r2 * self.Cdmdz / 3.0
        numerator = np.power(time_term + self.r_init,3.0) - self.r_init_cubed
        denominator = self.Cdmdz
        return numerator/denominator
    
    def radius_from_z(self,z):
        return np.power(3.0 * (self.initial_mass + self.dmdz * z) / (np.pi * 4.0 * self.ice_density),1.0/3.0)
    
    # Function is for an UNOBSTRUCTED (frontier) particle
    def analytical_z(self,t):
        # Based on a direct solution to the first-order ODE
        # Identical to analytical_z_alternative, but easier to integrate to get analytical_x
        # since dx(t)/dt = shear * z(t)
        Axt = self.factor_A * t
        c1 = self.factor_C1
        poly = Axt*Axt*Axt + 3.0*Axt*Axt*c1 + 3.0*Axt*c1*c1 + c1*c1*c1
        return (1.0/27.0) * poly - self.factor_B
    
    # Function is for an UNOBSTRUCTED (frontier) particle
    def analytical_x(self,t):
        Axt = self.factor_A * t
        c1 = self.factor_C1
        poly = 0.25*Axt*Axt*Axt*t + Axt*Axt*c1*t + 1.5*Axt*c1*c1*t + (c1*c1*c1 - 27.0*self.factor_B)*t
        return (self.wind_shear/27.0) * poly
    
    # Function is for an UNOBSTRUCTED (frontier) particle
    def integrate(self,dt,x,z,radius):
        dx = z*self.wind_shear*dt
        fall_speed = self.dzdt(radius)
        dz = dt * fall_speed
        old_mass = self.ice_density * 4.0 * np.pi * radius * radius * radius / 3.0
        new_mass = old_mass + self.dmdz * dz
        new_radius = np.cbrt(3.0 * new_mass / (4.0 * np.pi * self.ice_density))
        return (x+dx, z+dz, new_radius)
    
    # Function is for an OBSTRUCTED (follower) particle
    def integrate_follower(self,t,dt,x,z,radius):
        # t must be time since beginning
        # Have we crossed the boundary left by the leader particles?
        if self.in_fresh(t,x,z):
            return self.integrate(dt,x,z,radius)
        else:
            dx = z*self.wind_shear*dt
            dz = (self.dzdt*radius*radius) * dt
            return(x+dx,z+dz,r)
        
    def in_fresh(self,t,x,z):
        # Need an analytical function which divides 3D spacetime into scoured (frontier particles have passed)
        # and fresh (no particles have yet passed)
        # Need x as a function of z for the unobstructed particles in order to solve this
        return False
    
    def simulate_particle(self,t_end,dt):
        r = self.r_init
        t = 0
        z = 0
        x = 0
        n_times = int(np.ceil(t_end/dt)) + 1
        i_time = 0
        x_vec = np.zeros(n_times) + np.nan
        z_vec = np.zeros(n_times) + np.nan
        t_vec = np.zeros(n_times) + np.nan
        r_vec = np.zeros(n_times) + np.nan
        x_vec[0] = x
        r_vec[0] = r
        t_vec[0] = t
        z_vec[0] = z
        while t < t_end:
            (x,z,r) = self.integrate(dt,x,z,r)
            i_time += 1
            t += dt
            x_vec[i_time] = x
            t_vec[i_time] = t
            r_vec[i_time] = r
            z_vec[i_time] = z
        return (t_vec,x_vec,z_vec,r_vec)

class fall_simulator_variable_density:
    ice_density = 917.0 # kg/m3
    
    def __init__(self,rh_i=1.2,cruise_temperature=216.65,cruise_pressure=22632.1,engine_number_ei=1.0e14,
                 fuel_kg_per_second=1.0,true_air_speed=250.0,dz_boundary=0.1,wind_shear=1.0e-3,ei_h2o=1.25,
                 initial_depth=100,initial_width=10,lapse_rate=9.8,layer_depth=1.0,rh_i_below=0.6):
        # Default values reflect ISA at 11 km
        self.cruise_temperature = cruise_temperature # K
        self.cruise_pressure = cruise_pressure # Pa
        self.dz_boundary = dz_boundary
        self.engine_number_ei = engine_number_ei
        self.fuel_kg_per_second = fuel_kg_per_second # From all engines combined
        self.true_air_speed = true_air_speed # m/s
        self.kg_per_meter = self.fuel_kg_per_second / self.true_air_speed
        # width: 0,0 is the upper left limit of the contrail initialization
        self.initial_width = initial_width # m
        self.initial_depth = initial_depth # m
        self.initial_area = self.initial_width * self.initial_depth # meters squared
        self.particles_per_second = self.engine_number_ei * self.fuel_kg_per_second
        self.initial_number_density = self.particles_per_second / self.initial_area
        self.particle_number_density = self.initial_number_density * 1.0e-3 # Assume rapid dilution
        self.issl_rel_humidity_over_ice = rh_i
        self.wind_shear = wind_shear # 0.001 to 0.01 s-1 typical (Schumann 2012)
        self.ei_h2o = ei_h2o # kg H2O per kg fuel
        self.lapse_rate = lapse_rate * 1.0e-3 # Convert from K/km to K/m
        self.layer_depth = layer_depth * 1.0e3 # Convert from km to m
        self.nonissl_rel_humidity_over_ice = rh_i_below # RHi outside of the layer

        # Calculate initial and derived quantities
        initial_air_density = calculate_air_density(cruise_temperature,cruise_pressure)
        initial_p_sat = p_sat_ice(cruise_temperature)
        self.molar_conversion = 28.97/18.0
        initial_saturation_specific_humidity = initial_p_sat / (cruise_pressure * self.molar_conversion)
        initial_specific_humidity = initial_saturation_specific_humidity * self.issl_rel_humidity_over_ice
        #r_init = 1.0e-9 # 1 nm
        #initial_mass = (4.0/3.0) * np.pi * ice_density * r_init * r_init * r_init # kg
        self.fuel_water_per_second = self.fuel_kg_per_second * self.ei_h2o
        initial_ambient_water_per_second = self.true_air_speed * self.initial_area * initial_air_density * (initial_specific_humidity - initial_saturation_specific_humidity)
        initial_water_per_second = self.fuel_water_per_second + initial_ambient_water_per_second
        self.initial_mass = (initial_water_per_second / self.particles_per_second)
        self.r_init = np.power(3.0 * self.initial_mass / (4.0 * self.ice_density * np.pi),1.0/3.0)
        #self.dzdt_r2 = self.calc_dzdt_r2(self.ice_density,self.air_density,self.dynamic_viscosity)
        #self.dmdz = self.air_density * (self.specific_humidity - self.saturation_specific_humidity) / (self.dz_boundary * self.particle_number_density)
        self.r_init_cubed = self.r_init * self.r_init * self.r_init # Since we are defining it anyway...
    
    def temperature_from_z(self,z):
        return self.cruise_temperature + self.lapse_rate * z
    
    def density_from_z(self,z):
        temperature = self.temperature_from_z(z)
        return self.pressure_from_z(z) * air_molar_mass / (universal_gas_constant * temperature)
        #factor_b = np.power(temperature/self.cruise_temperature,air_molar_mass * g0 / (self.lapse_rate * universal_gas_constant))
        #return factor_a * factor_b
    
    def pressure_from_z(self,z):
        temperature = self.temperature_from_z(z)
        factor_b = np.power(temperature/self.cruise_temperature,air_molar_mass * g0 / (self.lapse_rate * universal_gas_constant))
        return self.cruise_pressure * factor_b
        
    @staticmethod
    def calc_dzdt_r2(air_density,dynamic_viscosity,ice_density=917.0):
        return 2.0 * g0 * (ice_density - air_density) / (9.0 * dynamic_viscosity)
    
    @staticmethod
    def calc_fallspeed(radius,air_density,dynamic_viscosity):
        return radius * radius * fall_simulator_variable_density.calc_dzdt_r2(air_density,dynamic_viscosity)
    
    # Function is for an UNOBSTRUCTED (frontier) particle
    def integrate(self,dt,x,z,radius):
        dx = z*self.wind_shear*dt
        temperature = self.temperature_from_z(z)
        pressure = self.pressure_from_z(z)
        air_density = calculate_air_density(temperature,pressure)
        dynamic_viscosity = estimate_dynamic_viscosity(temperature)
        
        p_sat = p_sat_ice(temperature)
        saturation_specific_humidity = p_sat / (pressure * self.molar_conversion)
        if z > self.layer_depth:
            specific_humidity = saturation_specific_humidity * self.nonissl_rel_humidity_over_ice
        else:
            specific_humidity = saturation_specific_humidity * self.issl_rel_humidity_over_ice
        
        fall_speed = self.calc_fallspeed(radius,air_density,dynamic_viscosity)
        #print(fall_speed,radius,air_density,dynamic_viscosity,temperature,pressure)
        dz = dt * fall_speed
        old_mass = self.ice_density * 4.0 * np.pi * radius * radius * radius / 3.0
        dmdz = max(-1*old_mass,(specific_humidity - saturation_specific_humidity) * air_density / (self.particle_number_density * self.dz_boundary))
        new_mass = old_mass + dmdz * dz
        new_radius = np.cbrt(3.0 * new_mass / (4.0 * np.pi * self.ice_density))
        return (x+dx, z+dz, new_radius)
    
    def simulate_particle(self,t_end,dt):
        r = self.r_init
        t = 0
        z = 0
        x = 0
        n_times = int(np.ceil(t_end/dt)) + 1
        i_time = 0
        x_vec = np.zeros(n_times) + np.nan
        z_vec = np.zeros(n_times) + np.nan
        t_vec = np.zeros(n_times) + np.nan
        r_vec = np.zeros(n_times) + np.nan
        x_vec[0] = x
        r_vec[0] = r
        t_vec[0] = t
        z_vec[0] = z
        while t < t_end:
            (x,z,r) = self.integrate(dt,x,z,r)
            i_time += 1
            t += dt
            x_vec[i_time] = x
            t_vec[i_time] = t
            r_vec[i_time] = r
            z_vec[i_time] = z
        return (t_vec,x_vec,z_vec,r_vec)
        

def simulate_fallstreak(rh_i=1.2,temperature=216.65,pressure=22632.1,engine_number_ei=1.0e14,fuel_flow_rate=1.0,true_air_speed=250.0,
                        wind_shear=1.0e-3,dz_boundary=0.1):
    air_density = pressure * air_molar_mass / (universal_gas_constant * temperature)
    fallsim = fall_simulator(rh_i,temperature,pressure,None,engine_number_ei,
                 fuel_flow_rate,true_air_speed,dz_boundary,wind_shear,ei_h2o=1.25,
                 initial_depth=100,initial_width=10,air_density=0.3639)
    
    # Get the frontier particle location as a function of time
    t_vec = np.arange(0,3600.0*24.0,60)
    z_vec = fallsim.analytical_z(t_vec)

    return t_vec, z_vec

def plot_example():
    import matplotlib.pyplot as plt
    
    plot_spatial = True
    dt = 10
    t_max = 3600 * 4
    t_vec = np.arange(0,t_max+dt/10,dt) # seconds
    n_times = t_vec.size
    fallsim = fall_simulator(rh_i=1.5)
    analytical_z = fallsim.analytical_z(t_vec)
    analytical_x = fallsim.analytical_x(t_vec)
    analytical_r = fallsim.radius_from_z(analytical_z)
    numerical_z = np.zeros(t_vec.size)
    numerical_x = np.zeros(t_vec.size)
    numerical_r = np.zeros(t_vec.size)
    r = fallsim.r_init
    numerical_r[0] = r
    z = 0
    x = 0
    for i_time in range(1,n_times):
        dt = t_vec[i_time] - t_vec[i_time-1]
        (x,z,r) = fallsim.integrate(dt,x,z,r)
        numerical_z[i_time] = z
        numerical_x[i_time] = x
        numerical_r[i_time] = r
        
    if plot_spatial:
        analytical_horz = analytical_x
        numerical_horz = numerical_x
    else:
        analytical_horz = t_vec
        numerical_horz = t_vec

    f, ax_arr = plt.subplots(2,2,figsize=(12,10))

    ax = ax_arr[0,1]
    ax.plot(analytical_x,-analytical_z,'r',label='analytical')
    ax.plot(numerical_x,-numerical_z,'--k',label='numerical')
    ax.set_xlabel('X distance, m')
    ax.set_ylabel('Fall distance, m')
    ax.legend()

    ax = ax_arr[0,0]
    ax.plot(t_vec/3600,-analytical_z,'r',label='analytical')
    ax.plot(t_vec/3600,-numerical_z,'--k',label='numerical')
    ax.set_xlabel('Time, hours')
    ax.set_ylabel('Fall distance, m')
    ax.legend()

    ax = ax_arr[1,0]
    ax.plot(t_vec/3600,analytical_r*1e6,'r',label='analytical')
    ax.plot(t_vec/3600,numerical_r*1e6,'--k',label='numerical')
    ax.legend()
    ax.set_xlabel('Time, hours')
    ax.set_ylabel('Radius, um')

if __name__ == '__main__':
    for rh_i in [1.01,1.05,1.1,1.2,1.3,1.4]:
        t_vec, z_vec = simulate_fallstreak(rh_i=rh_i)
        t_crossing = t_vec[np.argmin(np.abs(z_vec - 1000.0))] / 60.0
        print(f' --> RHi = {rh_i:5.1%}: Contrail crosses 1000 m after {t_crossing:6.1f} minutes')
