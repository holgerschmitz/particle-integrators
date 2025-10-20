from sys import stderr
import numpy as np
from util import makeNtRange
from interfaces import Particle, Scheme
from fields import ConstantField
from scipy import constants as sc

# Testing simple gyro motion in a constant magnetic field
# The particle is initialized with a velocity perpendicular to the magnetic field
# The particle should gyrate with a frequency of omega = q*B/(gamma*m)

# Variations:
# **curve**: Plots the trajectory of a particle in a constant magnetic field over 50 periods.
#            Input:
#            - `x1` parameter defines the initial Lorentz factor of the particle, default 0.8
#            - `x2` parameter defines the time step size relative to the larmor period q B / gamma m
#
#            Output:
#            - t: time normalized by the larmor period
#            - x: x position of the particle
#            - y: y position of the particle
#            - z: z position of the particle
#            - ux: x momentum of the particle
#            - uy: y momentum of the particle
#            - uz: z momentum of the particle

# **scan_nt**: Scans the time step size and writes out different error metrics for each dt.
#              Input:
#              - `x1` parameter defines the initial Lorentz factor of the particle, default 0.8
#
#              The error metrics are:
#              - dPhi: error in the azimuthal angle of the momentum (phase error)
#              - mag: error in the magnitude of the momentum
#              - dMag: relative error in the magnitude of the momentum


def singleTrajectory(scheme: Scheme, gamma: float, dt: float):
    if (gamma == None):
        gamma = 0.8              
    if (dt == None):
        dt = 0.01
    
    u0 = np.sqrt(gamma**2 - 1) # normalized relativistic velocity

    p = Particle([0,0,0], [u0*sc.c,0,0])
    field = ConstantField([0,0,0], [0,0,1])
    t = 0

    print(f'{t/(2*sc.pi*gamma)} {p.x[0]} {p.x[1]} {p.x[2]} {p.u[0]/sc.c} {p.u[1]/sc.c} {p.u[2]/sc.c}')
    for i in range(int(50*2*sc.pi*gamma/dt)):
        scheme.push(p, t, field, dt)
        t += dt
        print(f'{t/(2*sc.pi*gamma)} {p.x[0]} {p.x[1]} {p.x[2]} {p.u[0]/sc.c} {p.u[1]/sc.c} {p.u[2]/sc.c}')

def scanNt(scheme: Scheme, gamma: float):
    if (gamma == None):
        gamma = 2
    
    beta = np.sqrt(1-1/gamma**2)
    u0 = gamma*beta # normalized relativistic velocity

    cycles = 1
    field = ConstantField([0,0,0], [0,0,1])
    for Nt in makeNtRange(0, 3, 5, 2):
        p = Particle([0,0,0], [u0*sc.c,0,0])
        dt = 2*np.pi*gamma/Nt

        for i in range(cycles*Nt):
            t = i*dt
            scheme.push(p, t, field, dt)
        T = 2*np.pi*cycles

        dPhi = np.arctan2(p.u[1], p.u[0])     # expecting zero phase after an integer number of cycles
        if (dPhi > np.pi):
            dPhi -= 2*np.pi
        mag = np.linalg.norm(p.u)
        magExp = sc.c * u0
        dMag = (mag - magExp)/magExp
        print(f'{1/Nt} {dPhi} {mag} {dMag}')


def gyromotion(scheme: Scheme, variant: str, x1: float, x2: float):
    if (variant == ''):
        variant = 'curve'
    
    match (variant):
        case 'curve':
            singleTrajectory(scheme, x1, x2)
        case 'scan_nt':
            scanNt(scheme, x1)
        case _:
            print(f'Unknown variant: {variant} in gyromotion\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in gyromotion')
