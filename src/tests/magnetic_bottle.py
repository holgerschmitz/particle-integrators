from fields import MagneticBottleField
from interfaces import Particle, Scheme, Vector
from util import makeNtRange
from scipy import constants as sc
import numpy as np
from sys import stderr

# Testing a particle in a magnetic bottle field as described in
#   B. Ripperda, F. Bacchini, J. Teunissen, C. Xia, O. Porth, L. Sironi, G. Lapenta, and R. Keppens,
#   “A Comprehensive Comparison of Relativistic Particle Integrators,” The Astrophysical Journal
#   Supplement Series 235, 21 (2018), Section 3.2.1
#
# The particle should exhibit cyclotron motion along with mirroring (bouncing) between regions of high magnetic field.
# Conservation of energy and magnetic moment μ = γ²v⊥²/B should be observed

# Variations:
# **curve**: Plots the trajectory of a particle in a magnetic bottle field over several mirror periods.
#            Input:
#            - `x1` parameter defines the initial Lorentz factor of the particle, default 2.0
#            - `x2` parameter defines the initial pitch angle in degrees, default 45.0
#            - `x3` parameter defines the size of the bottle in units of the Larmor radius, default 10.0
#            Output:
#            - t: time normalized by the cyclotron period
#            - x: x position of the particle
#            - y: y position of the particle
#            - z: z position of the particle
#            - ux: x momentum of the particle
#            - uy: y momentum of the particle
#            - uz: z momentum of the particle
#            - Bx: x component of the magnetic field at the particle position
#            - By: y component of the magnetic field at the particle position
#            - Bz: z component of the magnetic field at the particle position
#            - dE: relative error in the particle energy
#            - dμ: relative error in the magnetic moment

# **scan_nt**: Scans the time step size and writes out different error metrics for each dt.
#              Input:
#              - `x1` parameter defines the initial Lorentz factor of the particle, default 2.0
#              - `x2` parameter defines the initial pitch angle in degrees, default 45.0
#              - `x3` parameter defines the size of the bottle in units of the Larmor radius, default 10.0
#              The error metrics are:
#              - dE: maximum relative error in the particle energy during the simulation
#              - dμ: maximum relative error in the magnetic moment during the simulation

def calculate_magnetic_moment(particle_velocity: Vector, magnetic_field: Vector, gamma: float) -> float:
    B_mag = np.linalg.norm(magnetic_field)
    
    if B_mag <= 0:
        return 0.0
    
    B_unit = [magnetic_field[0]/B_mag, magnetic_field[1]/B_mag, magnetic_field[2]/B_mag]
    
    u_dot_B = particle_velocity[0]*B_unit[0] + particle_velocity[1]*B_unit[1] + particle_velocity[2]*B_unit[2]
    u_parallel = [u_dot_B * B_unit[0], u_dot_B * B_unit[1], u_dot_B * B_unit[2]]    
    u_perp_squared = (particle_velocity[0] - u_parallel[0])**2 + \
                     (particle_velocity[1] - u_parallel[1])**2 + \
                     (particle_velocity[2] - u_parallel[2])**2
    
    mu = gamma**2 * u_perp_squared / B_mag
    
    return mu

def singleTrajectory(scheme: Scheme, gamma_initial: float, pitch_angle: float, L_factor: float):
    if gamma_initial is None:
        gamma_initial = 2.0
    if pitch_angle is None:
        pitch_angle = 45.0
    if L_factor is None:
        L_factor = 10.0
    
    # Ripperda et al uses 1 in SI
    q = 1 # 1 C
    m = 1 # 1 kg
    B0 = 1.0e6  # Tesla
    
    pitch_angle = pitch_angle * np.pi / 180.0
    
    u_total = sc.c * np.sqrt(gamma_initial**2 - 1)
    u_parallel = u_total * np.cos(pitch_angle)
    u_perp = u_total * np.sin(pitch_angle)
        
    r_larmor = m * u_perp / (q * B0)
    omega_c = q * B0 / (gamma_initial * m)
    T_c = 2 * np.pi / omega_c  # Cyclotron period
    
    L = L_factor * r_larmor
    
    p = Particle([-r_larmor, 0.0, 0.0], [0.0, u_perp, u_parallel], q, m)
    field = MagneticBottleField(B0, L)
    
    # initial values for diagnostics
    gamma = p.gamma()
    energy_initial = gamma * m * sc.c**2    
    B_initial_vec = field.B(p.x, 0.0)
    mu_initial = calculate_magnetic_moment(p.u, B_initial_vec, gamma)
    
    dt = 0.05 * 2 * np.pi / omega_c
    t = 0.0
    i = 0
    while t < 10 * L_factor * T_c:
        B_vec = field.B(p.x, t)        
        gamma = p.gamma()
        energy = gamma * m * sc.c**2        
        mu = calculate_magnetic_moment(p.u, B_vec, gamma)

        # Print diagnostics every few steps
        if i % 100 == 0:
            print(f"{t/T_c:.6f} {p.x[0]:.6e} {p.x[1]:.6e} {p.x[2]:.6e} "
                  f"{p.u[0]/sc.c:.6f} {p.u[1]/sc.c:.6f} {p.u[2]/sc.c:.6f} "
                  f"{B_vec[0]:.6f} {B_vec[1]:.6f} {B_vec[2]:.6f} "
                  f"{np.abs(energy - energy_initial)/energy_initial:.6e} "
                  f"{np.abs(mu - mu_initial)/mu_initial:.6e}")
        
        scheme.push(p, t, field, dt)
        t += dt
        i += 1

def scanNt(scheme: Scheme, gamma_initial: float, pitch_angle: float, L_factor: float):
    if gamma_initial is None:
        gamma_initial = 2.0
    if pitch_angle is None:
        pitch_angle = 45.0
    if L_factor is None:
        L_factor = 10.0
    
    # Ripperda uses 1 in SI
    q = 1 # 1 C
    m = 1 # 1 kg
    B0 = 1.0e6  # Tesla
    
    pitch_angle = pitch_angle * np.pi / 180.0
    
    u_total = sc.c * np.sqrt(gamma_initial**2 - 1)
    u_parallel = u_total * np.cos(pitch_angle)
    u_perp = u_total * np.sin(pitch_angle)

    r_larmor = m * u_perp / (q * B0)
    omega_c = q * B0 / (gamma_initial * m)
    T_c = 2 * np.pi / omega_c
    
    L = L_factor * r_larmor
    
    field = MagneticBottleField(B0, L)
        
    for Nt in makeNtRange(0, 3, 5, 2):
        p = Particle([-r_larmor, 0.0, 0.0], [0.0, u_perp, u_parallel], q, m)
        
        dt = T_c / Nt  # Time step
        t = 0.0
        
        # Calculate initial values
        gamma_initial = p.gamma()
        energy_initial = gamma_initial * m * sc.c**2
        B_initial_vec = field.B(p.x, 0.0)
        mu_initial = calculate_magnetic_moment(p.u, B_initial_vec, gamma_initial)
        
        # Track maximum errors
        max_energy_error = 0.0
        max_mu_error = 0.0
        
        while t < 10 * L_factor * T_c:
            scheme.push(p, t, field, dt)
            t += dt
            
            B_vec = field.B(p.x, t)
            gamma = p.gamma()
            energy = gamma * m * sc.c**2
            mu = calculate_magnetic_moment(p.u, B_vec, gamma)
            
            # Calculate errors
            energy_error = abs(energy - energy_initial) / energy_initial
            mu_error = abs(mu - mu_initial) / mu_initial
            max_energy_error = max(max_energy_error, energy_error)
            max_mu_error = max(max_mu_error, mu_error)
        
        print(f"{dt/T_c:.6e} {max_energy_error:.6e} {max_mu_error:.6e}")

def magnetic_bottle(scheme: Scheme, variant: str, x1: float, x2: float, x3: float):
    if variant == '':
        variant = 'curve'
    
    match variant:
        case 'curve':
            singleTrajectory(scheme, x1, x2, x3)
        case 'scan_nt':
            scanNt(scheme, x1, x2, x3)
        case _:
            print(f'Unknown variant: {variant} in magnetic bottle\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in magnetic bottle')
