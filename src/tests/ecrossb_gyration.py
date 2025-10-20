from sys import stderr
import numpy as np
from util import makeNtRange
from interfaces import Particle, Scheme
from fields import ConstantField
from scipy import constants as sc

# Testing gyration in an ExB field.
# The particle is initialized with a velocity perpendicular to the magnetic field and electric field.
# The particle motion consists of a gyration, Lorentz boosted into the simulation frame.

# Variations:
# **curve**: Plots the trajectory of a particle in a constant magnetic field and electric field
#            Input:
#            - `x1` parameter defines the initial gamma of the particle in the Lorentz boosted frame
#            - `x2` parameter defines the gamma of the Lorentz boost and corresponds to the drift velocity
#            - `x3` parameter defines the time step size in the Lorentz boosted frame
#
#            Output:
#            - t: time normalized by the larmor period
#            - x: x position of the particle
#            - y: y position of the particle
#            - z: z position of the particle
#            - ux: normalised x momentum of the particle
#            - uy: normalised y momentum of the particle
#            - uz: normalised z momentum of the particle
#
# **scan_nt**: Scans the time step size in the Lorentz boosted frame and detects the time at which the particle
#              has completed 10 gyrations by checking the zero y velocity
#              Input:
#              - `x1` parameter defines the initial gamma of the particle in the Lorentz boosted frame
#              - `x2` parameter defines the gamma of the Lorentz boost and corresponds to the drift velocity
#
#              The error metrics are:
#              - t_zero: time after 10 gyrations normalized by the larmor period
#              - t_err: error in the time after 10 gyrations normalized by the larmor period
#              - x_err_rel: relative error in the x-position after 10 agyrations


def singleTrajectory(scheme: Scheme, gamma: float, gammaL: float, dt: float):
    if (gamma == None):
        gamma = 2.0
    if (gammaL == None):
        gammaL = 2.0
    if (dt == None):
        dt = 0.01
    
    # Particle quantities in the Lorentz boosted frame
    beta = np.sqrt(1-1/gamma**2)
    # Lorentz boosted frame
    betaL = np.sqrt(1-1/gammaL**2)
    uL = gammaL*betaL
    # Particle quantities in the simulation frame
    betap = (beta + betaL)/(1 + beta*betaL)
    gammap = 1/np.sqrt(1 - betap**2)
    u0p = gammap*betap

    p = Particle([0,0,0], [u0p*sc.c,0,0])
    field = ConstantField([0,uL*sc.c,0], [0,0,gammaL])

    t = 0
    dt = 2*sc.pi*dt/gammaL

    print(f'{t/(2*sc.pi)} {p.x[0]} {p.x[1]} {p.x[2]} {p.u[0]/sc.c} {p.u[1]/sc.c} {p.u[2]/sc.c}')
    cycles = 0
    while (cycles < 10):
        uy_before = p.u[1]
        scheme.push(p, t, field, dt)

        # A cycle is counted when the particle y-velocity changes sign from positive to negative
        if (uy_before > 0 and p.u[1] < 0):
            cycles += 1
        
        t += dt
        print(f'{t/(2*sc.pi)} {p.x[0]} {p.x[1]} {p.x[2]} {p.u[0]/sc.c} {p.u[1]/sc.c} {p.u[2]/sc.c}')

def scanNt(scheme: Scheme, gamma: float, gammaL: float):
    if (gamma == None):
        gamma = 2.0
    if (gammaL == None):
        gammaL = 2.0

    # Particle quantities in the Lorentz boosted frame
    beta = np.sqrt(1-1/gamma**2)
    # Lorentz boosted frame
    betaL = np.sqrt(1-1/gammaL**2)
    uL = gammaL*betaL
    # Particle quantities in the simulation frame
    betap = (beta + betaL)/(1 + beta*betaL)
    gammap = 1/np.sqrt(1 - betap**2)
    u0p = gammap*betap

    field = ConstantField([0,uL*sc.c,0], [0,0,gammaL])
    Omega = 1/(gamma*gammaL)

    for Nt in makeNtRange(0, 3, 5, 2):
        p = Particle([0,0,0], [u0p*sc.c,0,0])
        field = ConstantField([0,uL*sc.c,0], [0,0,gammaL])
        dt = 2*np.pi*gammaL/Nt
        t = 0

        cycles = 0
        while (cycles < 10):
            uy_before = p.u[1]
            x_before = p.x[0]
            scheme.push(p, t, field, dt)

            # A cycle is counted when the particle y-velocity changes sign from positive to negative
            if (uy_before > 0 and p.u[1] < 0):
                cycles += 1
            t += dt

        # time at which the particle has zero y velocity
        t_zero = t - dt*(p.u[1]/(p.u[1] - uy_before))
        # position at which the particle has zero y velocity
        x_zero = x_before + (p.x[0] - x_before)*uy_before/(uy_before - p.u[1])
        # error in the time at which the particle has zero y velocity
        t_err = (t_zero - 10*2*sc.pi/Omega)/(2*sc.pi/Omega)
        # relative error in the x-position after 10 periods
        x_err_rel = (x_zero - t_zero*betaL*sc.c)/(t_zero*betaL*sc.c)

        print(f'{dt/(2*np.pi*gammaL)} {t_zero/(2*sc.pi)} {t_err} {x_err_rel}')

def ecrossb_gyration(scheme: Scheme, variant: str, x1: float, x2: float, x3: float):
    if (variant == ''):
        variant = 'curve'
    
    match (variant):
        case 'curve':
            singleTrajectory(scheme, x1, x2, x3)
        case 'scan_nt':
            scanNt(scheme, x1, x2)
        case _:
            print(f'Unknown variant: {variant} in ecrossb_gyration\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in ecrossb_gyration')
