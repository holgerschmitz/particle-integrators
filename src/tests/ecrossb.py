from sys import stderr
import numpy as np
from util import makeNtRange
from interfaces import Particle, Scheme
from fields import ConstantField
from scipy import constants as sc

# Testing drift in an ExB field
# The particle is initialized with a velocity perpendicular to the magnetic field and electric field
# The fields are chosen such that E = -v x B, where v is the particle velocity.
# The particle moves without gyration in a straight line/

# Variations:
# **curve**: Plots the trajectory of a particle in a constant magnetic field and electric field
#            Input:
#            - `x1` parameter defines the initial Lorentz factor of the particle, default 0.8
#            - `x2` parameter defines the time step size relative to the larmor period q B / gamma m
#
#            Output:
#            - t: time normalized by the larmor period
#            - x: x position of the particle normalized by the initial velocity
#            - y: y position of the particle normalized by the initial velocity
#            - z: z position of the particle normalized by the initial velocity
#            - ux: x momentum of the particle
#            - uy: y momentum of the particle
#            - uz: z momentum of the particle
#
# **scan_nt**: Scans the time step size and writes out different error metrics for each dt
#              Input:
#              - `x1` parameter defines the initial Lorentz factor of the particle, default 0.8
#
#              The error metrics are:
#              - y_err: maximum departure from y=0 normalised by the initial velocity
#              - z_err: maximum departure from z=0 normalised by the initial velocity
#              - uy_err: maximum y momentum error normalized by the initial momentum
#              - uz_err: maximum z momentum error normalized by the initial momentum
#              - uphi_err: maximum azimuthal angle of the momentum
#              - gamma_err: maximum relative error in the kinetic energy

def singleTrajectory(scheme: Scheme, gamma: float, dt: float):
    if (gamma == None):
        gamma = 0.8              
    if (dt == None):
        dt = 0.01
    
    beta = np.sqrt(1-1/gamma**2)
    u0 = gamma*beta # normalized relativistic velocity

    p = Particle([0,0,0], [u0*sc.c,0,0])
    field = ConstantField([0,beta*sc.c,0], [0,0,1.0])

    t = 0
    dt = 2*sc.pi*dt*gamma

    uphi_err = 0
    gamma_err = 0

    print(f'{t/(2*sc.pi*gamma)} {p.x[0]} {p.x[1]} {p.x[2]} {p.u[0]} {p.u[1]} {p.u[2]} 0')
    for i in range(10*int(2*sc.pi*gamma**3/dt)):
        # Depending on the parameters and the scheme, the particle performs a periodic motion
        # away from the exact solution. The required duration of the simulation was found empirically.
        # This should be checked for each scheme and parameter combination.
        scheme.push(p, t, field, dt)
        t += dt

        uphi_err = max(uphi_err, np.abs(np.arctan2(p.u[1], p.u[0])))
        gamma_err = max(gamma_err, np.abs(p.gamma() - gamma))

        if i % int(max(1, 0.01*gamma**2)) == 0:
            print(f'{t/(2*sc.pi*gamma)} {p.x[0]/(beta*sc.c)} {p.x[1]/(beta*sc.c)} {p.x[2]/(beta*sc.c)} {p.u[0]} {p.u[1]} {p.u[2]}')

    print(f'# {uphi_err} {gamma_err/(gamma-1)}')


def scanNt(scheme: Scheme, gamma: float):
    if (gamma == None):
        gamma = 0.8
    
    beta = np.sqrt(1-1/gamma**2)
    u0 = gamma*beta # normalized relativistic velocity

    field = ConstantField([0,beta*sc.c,0], [0,0,1.0])
    for Nt in makeNtRange(0, 3, 5, 2):
        t = 0
        dt = 2*sc.pi*gamma/Nt
        p = Particle([0,0,0], [u0*sc.c,0,0])
        
        y_err  = 0
        z_err  = 0

        uy_err  = 0
        uz_err  = 0
        uphi_err = 0
        gamma_err = 0

        for i in range(10*int(2*sc.pi*gamma**3/dt)):
            # Depending on the parameters and the scheme, the particle performs a periodic motion
            # away from the exact solution. The required duration of the simulation was found empirically.
            # This must be manually checked for each scheme and parameter combination.
            t = i*dt
            scheme.push(p, t, field, dt)

            y_err = max(y_err, np.abs(p.x[1]))
            z_err = max(z_err, np.abs(p.x[2]))
            uy_err = max(uy_err, np.abs(p.u[1]))
            uz_err = max(uz_err, np.abs(p.u[2]))
            uphi_err = max(uphi_err, np.abs(np.arctan2(p.u[1], p.u[0])))
            gamma_err = max(gamma_err, np.abs(p.gamma() - gamma))
        print(f'{dt} {y_err/(beta*sc.c)} {z_err/(beta*sc.c)} {uy_err/(u0*sc.c)} {uz_err/(u0*sc.c)} {uphi_err} {gamma_err/(gamma-1)}')

def ecrossb(scheme: Scheme, variant: str, x1: float, x2: float):
    if (variant == ''):
        variant = 'curve'
    
    match (variant):
        case 'curve':
            singleTrajectory(scheme, x1, x2)
        case 'scan_nt':
            scanNt(scheme, x1)
        case _:
            print(f'Unknown variant: {variant} in ecrossb\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in ecrossb')
