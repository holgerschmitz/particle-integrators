from fields import OscillatingEField
from interfaces import Particle, Scheme
from util import makeNtRange
from scipy import constants as sc
from scipy.special import ellipk, ellipkinc
import numpy as np
from sys import stderr

# Testing motion of a particle gyrating in a B_z field with oscillating E_z = E_0 cos(ω t)
# The trajectory can be integrated exactly:
# u_z = (q E_0)/(m ω) sin(ω t)
# u_x = u_⊥ cos(φ(t))
# u_y = u_⊥ sin(φ(t))
# dφ/dt = - qB_0/(γ_⊥ m) * 1/sqrt(1+a^2*sin(ω t))
# where a = (q E_0)/(γ_⊥ m ω c) and γ_⊥ = sqrt(1 + u_⊥²/c²)
#
# Variations:
# **curve**: Plots the trajectory of a particle in the oscillating E_z field over several cyclotron periods.
#            Input:
#            - `x1` parameter defines the normalized amplitude a_0 = (q E_0)/(m ω c), default 0.1
#            - `x2` parameter defines the initial Lorentz factor associated with the perpendicular velocity, default 1.1
#            - `x3` parameter defines the frequency of the oscillating field normalized to the cyclotron frequency, default 0.5
#            Output:
#            - t: time normalized by the cyclotron period
#            - x: x position of the particle
#            - y: y position of the particle
#            - z: z position of the particle
#            - ux: x momentum of the particle
#            - uy: y momentum of the particle
#            - uz: z momentum of the particle
#            - ux_exact: exact x momentum of the particle
#            - uy_exact: exact y momentum of the particle
#            - uz_exact: exact z momentum of the particle
#
# **scan_nt**: Scans the time step size and writes out different error metrics for each dt.
#              Input:
#              - `x1` parameter defines the normalized amplitude a_0 = (q E_0)/(m ω c), default 0.1
#              - `x2` parameter defines the initial Lorentz factor associated with the perpendicular velocity, default 1.1
#              - `x3` parameter defines the frequency of the oscillating field normalized to the cyclotron frequency, default 0.5
#              The error metrics are:
#              - dE: maximum relative error in the particle energy during the simulation
#              - phase: error in the gyrophase at the end of the simulation
#              - max_phase: maximum error in the gyrophase during the simulation
#              - duz: error in the parallel velocity at the end of the simulation

def exact_solution(t: float, u_perp: float, E0: float, B0: float, omega: float, q: float, m: float):
    gamma_perp = np.sqrt(1 + (u_perp/sc.c)**2)
    a = q * E0 / (m * omega * sc.c * gamma_perp)    
    u_z = (q * E0) / (m * omega) * np.sin(omega * t)
    
    # Calculate azimuthal angle using elliptic integrals
    # From Mathematica: Integrate[1/Sqrt[1+a^2*Sin[ω*x]^2],{x,0,t}]
    # = (EllipticF(π*FractionalPart((t*ω)/π),-a^2) + 
    #    (EllipticK(-a^2) + EllipticK(a^2/(1+a^2))/Sqrt(1+a^2)) * IntegerPart((t*ω)/π)) / ω
    
    omega_c = q * B0 / (gamma_perp * m)
    
    if a < 1e-10:
        # For very small a, use linear approximation
        phi_integral = t
    else:
        omega_t = omega * t
        
        # Number of complete periods
        n_periods = int(omega_t / np.pi)
        fractional_part = (omega_t / np.pi) - n_periods
        
        # Parameters for elliptic integrals
        m1 = -a**2
        m2 = a**2 / (1 + a**2)
        
        # Incomplete elliptic integral for fractional part
        phi_frac = np.pi * fractional_part
        F_incomplete = ellipkinc(phi_frac, m1)
        
        # Complete elliptic integrals for full periods
        K1 = ellipk(m1)
        K2 = ellipk(m2)
        
        # Total integral value
        phi_integral = (F_incomplete + n_periods * (K1 + K2/np.sqrt(1 + a**2))) / omega
    
    phi = -omega_c * phi_integral    
    u_x = u_perp * np.cos(phi)
    u_y = u_perp * np.sin(phi)
    
    return np.array([u_x, u_y, u_z])

def singleTrajectory(scheme: Scheme, a0: float, gamma_perp: float, omega_norm: float):
    if a0 is None:
        a0 = 0.1
    if gamma_perp is None:
        gamma_perp = 1.1
    if omega_norm is None:
        omega_norm = 0.5
    
    # Physical parameters
    q = sc.e
    m = sc.m_e
    
    u_perp = sc.c * np.sqrt(gamma_perp**2 - 1)
    
    B0 = 1.0  # Tesla
    omega_c = q * B0 / (gamma_perp * m)
    omega = omega_norm * omega_c
    E0 = a0 * m * omega * sc.c / q
    
    # Initial conditions
    p = Particle([0.0, 0.0, 0.0], [u_perp, 0.0, 0.0], q, m)
    field = OscillatingEField([0.0, 0.0, E0], [0.0, 0.0, B0], omega)
    
    T_c = 2 * np.pi / omega_c
    dt = 0.01 * 2 * np.pi / omega_c
    t = 0.0
    while t < 5 * T_c:
        u_exact = exact_solution(t, u_perp, E0, B0, omega, q, m)
        
        print(f"{t/T_c:.6f} {p.x[0]:.6e} {p.x[1]:.6e} {p.x[2]:.6e} "
              f"{p.u[0]/sc.c:.6f} {p.u[1]/sc.c:.6f} {p.u[2]/sc.c:.6f} "
              f"{u_exact[0]/sc.c:.6f} {u_exact[1]/sc.c:.6f} {u_exact[2]/sc.c:.6f}")
        
        scheme.push(p, t, field, dt)
        t += dt

def scanNt(scheme: Scheme, a0: float, gamma_perp: float, omega_norm: float):
    if a0 is None:
        a0 = 0.1
    if gamma_perp is None:
        gamma_perp = 1.1
    if omega_norm is None:
        omega_norm = 0.5
    
    # Physical parameters
    q = sc.e
    m = sc.m_e
    
    u_perp = sc.c * np.sqrt(gamma_perp**2 - 1)
    
    B0 = 1.0  # Tesla
    omega_c = q * B0 / (gamma_perp * m)
    omega = omega_norm * omega_c
    E0 = a0 * m * omega * sc.c / q
    
    # Initial conditions
    p = Particle([0.0, 0.0, 0.0], [u_perp, 0.0, 0.0], q, m)
    field = OscillatingEField([0.0, 0.0, E0], [0.0, 0.0, B0], omega)

    T_c = 2 * np.pi / omega_c
    
    for Nt in makeNtRange(0, 3, 5, 2):
        p = Particle([0.0, 0.0, 0.0], [u_perp, 0.0, 0.0], q, m)
        
        
        # Initial energy
        gamma_initial = p.gamma()
        E_initial = gamma_initial * m * sc.c**2
        
        # Initialize maximum phase error tracking
        max_phase_error = 0.0
        
        # Integrate for ten cyclotron periods
        dt = T_c / Nt 
        t = 0.0
        for i in range(10*Nt):
            scheme.push(p, t, field, dt)
            t += dt
            
            # Calculate exact solution at current time
            u_exact = exact_solution(t, u_perp, E0, B0, omega, q, m)
            
            # Phase error (difference in perpendicular velocity direction)
            u_perp_sim = np.sqrt(p.u[0]**2 + p.u[1]**2)
            u_perp_exact = np.sqrt(u_exact[0]**2 + u_exact[1]**2)
            
            if u_perp_sim > 0 and u_perp_exact > 0:
                cos_phase_diff = (p.u[0]*u_exact[0] + p.u[1]*u_exact[1]) / (u_perp_sim * u_perp_exact)
                cos_phase_diff = np.clip(cos_phase_diff, -1, 1)  # Avoid numerical issues
                current_phase_error = np.arccos(cos_phase_diff)
                # Update maximum phase error
                max_phase_error = max(max_phase_error, current_phase_error)
        
        # Calculate final energy
        gamma_final = p.gamma()
        E_final = gamma_final * m * sc.c**2
        energy_error = abs(E_final - E_initial) / E_initial
        
        # Calculate exact solution at final time to get final phase error
        u_exact = exact_solution(t, u_perp, E0, B0, omega, q, m)
        
        # Final phase error (difference in perpendicular velocity direction)
        u_perp_sim = np.sqrt(p.u[0]**2 + p.u[1]**2)
        u_perp_exact = np.sqrt(u_exact[0]**2 + u_exact[1]**2)
        
        if u_perp_sim > 0 and u_perp_exact > 0:
            cos_phase_diff = (p.u[0]*u_exact[0] + p.u[1]*u_exact[1]) / (u_perp_sim * u_perp_exact)
            cos_phase_diff = np.clip(cos_phase_diff, -1, 1)  # Avoid numerical issues
            phase_error = np.arccos(cos_phase_diff)
        else:
            phase_error = 0.0
        
        # Error in z-velocity
        uz_error = abs(p.u[2] - u_exact[2]) / sc.c if abs(u_exact[2]) > 1e-10 else abs(p.u[2]) / sc.c
        
        print(f"{dt/T_c:.6e} {energy_error:.6e} {phase_error:.6e} {max_phase_error:.6e} {uz_error:.6e}")

def oscillating_ez(scheme: Scheme, variant: str, x1: float, x2: float, x3: float):
    if variant == '':
        variant = 'curve'
    
    match variant:
        case 'curve':
            singleTrajectory(scheme, x1, x2, x3)
        case 'scan_nt':
            scanNt(scheme, x1, x2, x3)
        case _:
            print(f'Unknown variant: {variant} in oscillating Ez\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in oscillating Ez')
