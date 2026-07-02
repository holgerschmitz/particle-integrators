from sys import stderr
import numpy as np
import math
from util import makeNtRange
from interfaces import Particle, Scheme
from fields import PlaneWaveField
from scipy import constants as sc

# Testing single particle motion in a plane wave field.
# The particle is initialized with zero momentum and placed at the origin
# The particle should follow a parabolic trajectory in the p_y -- p_x plane, and 
# have a constant of motion given by 
# γ - p_x / m c = 1 = const
#
# See:
# - A. V. Arefiev, G. E. Cochran, D. W. Schumacher, A. P. L. Robinson, and G. Chen, “Temporal
#   resolution criterion for correctly simulating relativistic electron motion in a high-intensity laser
#   field,” Physics of Plasmas 22, 013103 (2015)

# Variations:
# **parabola**: plots the p_y -- p_x trajectory of a particle in a plane wave over 500 laser periods
#               Input:
#               - `x1` parameter defines the time step size in terms of the laser period
#               - `x2` parameter defines the normalized vector potential a0 of the plane wave
#               Output:
#               - t: time normalized by the laser period
#               - phi: laser phase at the particle position
#               - x: x position of the particle normalized by the laser wavelength
#               - y: y position of the particle normalized by the laser wavelength
#               - py: normalized y momentum of the particle p_y / m c a_0
#               - px: normalized x momentum of the particle 2 p_x / m c a_0^2
#               - cmotion: constant of motion γ - p_x / m c
# **scan_nt**: scans the time step size in terms of the laser period and measures the error in the
#               constant of motion and maximum gamma reached by the particle
#               Input:
#               - `x1` parameter defines the normalized vector potential a0 of the plane wave
#               Output:
#               - dtFactor: time step size in terms of the laser period
#               - errCmotion: maximum error in the constant of motion
#               - errGamma: relative error in the maximum gamma reached by the particle

def parabola(scheme: Scheme, dtFactor: float, a0: float):
    if (dtFactor == None):
        dtFactor = 0.05
    if (a0 == None):
        a0 = 10.0

    lambda0 = 1.0e-6
    om = 2 * np.pi * sc.c / lambda0
    k = om / sc.c
    E0 = a0 * sc.m_e * sc.c * om / sc.e
    B0 = E0 / sc.c
    p = Particle([0.0,0.0,0.0], [0.0,0.0,0.0], sc.e, sc.m_e)
    field = PlaneWaveField([0,E0,0], [0,0,B0], [k, 0, 0], om)

    Px = 2* p.u[0] / (sc.c * a0**2)
    Py = p.u[1] / (sc.c * a0)
    cmotion = p.gamma() - p.u[0] / sc.c

    t = 0
    dt = dtFactor * 2 * np.pi / om
    print(f'{t*om} {t*om - k*p.x[0]} {p.x[0]/lambda0} {p.x[1]/lambda0} {Py} {Px} {cmotion}')
    for i in range(int(a0**2/dtFactor)):
        scheme.push(p, t, field, dt)
        Px = 2* p.u[0] / (sc.c * a0**2)
        Py = p.u[1] / (sc.c * a0)
        cmotion = p.gamma() - p.u[0] / sc.c
        t += dt
        print(f'{t*om} {t*om - k*p.x[0]} {p.x[0]/lambda0} {p.x[1]/lambda0} {Py} {Px} {cmotion}')

def scanNt(scheme: Scheme, a0: float):
    if (a0 == None):
        a0 = 10

    for Nt in [10, 100, 1000]: # makeNtRange(0, 4, 5, 2):
        dtFactor = 1 / Nt

        gammaStar = 1 + a0**2 / 2
        lambda0 = 1.0e-6
        om = 2 * np.pi * sc.c / lambda0
        k = om / sc.c
        E0 = a0 * sc.m_e * sc.c * om / sc.e
        B0 = E0 / sc.c
        p = Particle([0.0,0.0,0.0], [0.0,0.0,0.0], sc.e, sc.m_e)
        field = PlaneWaveField([0,E0,0], [0,0,B0], [k, 0, 0], om)
        dt = dtFactor * 2 * np.pi / om
        cmotion = p.gamma() - p.u[0] / sc.c
        
        maxCmotion = math.fabs(cmotion - 1)
        maxGamma = p.gamma()

        for i in range(int(a0**2/dtFactor)):
            t = i*dt
            scheme.push(p, t, field, dt)
            cmotion = p.gamma() - p.u[0] / sc.c
            maxCmotion = max(math.fabs(cmotion - 1), maxCmotion)
            maxGamma = max(p.gamma(), maxGamma)

        errCmotion = maxCmotion
        errGamma = math.fabs(maxGamma/gammaStar - 1)
        print(f'{dtFactor} {errCmotion} {errGamma}')
        

def planewave(scheme: Scheme, variant: str, x1: float, x2: float):
    if (variant == ''):
        variant = 'parabola'
    
    match (variant):
        case 'parabola':
            parabola(scheme, x1, x2)
        case 'scan_nt':
            scanNt(scheme, x1)
