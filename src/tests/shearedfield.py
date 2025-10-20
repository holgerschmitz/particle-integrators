from sys import stderr
import numpy as np
import math
from util import makeNtRange
from interfaces import Particle, Scheme
from fields import LinearField
from scipy import constants as sc

# Testing single particle motion in a static longitudinal harmonic electric field and 
# transverse sheared magnetic field. E and B both point in the z-direction and grow linearly 
# in the z and x--directions respectively.
# The particle is initialized with momentum in the y-direction and placed at the origin.

# The particle should follow a trajectory on a hyperellipse in the y -- p_y plane, and 
# have a constant of motion given by 
# I = p_y^2 + (p_z - A_z)^2 = const
# where A_z is the z--component of the vector potential

# Variations:
# **curve**: Plots the trajectory of a particle in a plane wave over 20 cycles
#            Values plotted are:
#            `t x y z px py pz H I`
#
#            Input:
#            - `x1`: initial normalised y-momentum (default 1.5)
#            - `x2`: normalised time step factor (default 0.05)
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
# **poincare**: Plots the Poincare section of the orbit by calculating the intersections with the x=0 plane
#               and plotting the corresponding y and Py values. Each orbit is followed for 1000 cycles.
#               The full Poincare plot is obtained by varying the initial normalised y-momentum Py
#               between 1.5 and 2.0.
#               Input:
#               - `x1`: gradient of the electric field magnitude (default 1.0)
#               - `x2`: gradient of the magnetic field magnitude (default 2.0)
#               - `x3`: time step factor (default 0.05)
#
# **scan_nt**: Scans the time step size and writes out different error metrics for each dt
#              Input:
#              - `x1`: gradient of the electric field magnitude (default 1.0)
#              - `x2`: gradient of the magnetic field magnitude (default 2.0)
#              - `x3`: initial normalised y-momentum (default 1.5)
#
#              The error metrics are:
#              - pzErr: maximum departure from zero canonical momentum
#              - cmotionErr: maximum relative error of the constant of motion
#              - hErr: maximum relative error of the total energy

# See also
# Higuera, A. v., & Cary, J. R. Physics of Plasmas, 24(5) 2017, https://doi.org/10.1063/1.4979989

def createParticleFromPyAndH(PyFactor: float, HInit: float):
    Py0 = PyFactor*sc.m_e*sc.c
    Px0 = math.sqrt(HInit**2 - (sc.m_e*sc.c**2)**2 - (sc.c*Py0)**2)/sc.c

    return Particle([0, 0, 0], [Py0/sc.m_e, 0, Px0/sc.m_e], sc.e, sc.m_e)

def createField(gradE: float, gradB: float):
    E0 = sc.m_e * sc.c / sc.e
    B0 = E0 / sc.c
    return LinearField([0, 0, E0], [0, 0, -gradE], [0, 0, B0], [gradB, 0, 0])

def singleTrajectory(scheme: Scheme, py: float, dtFactor: float):
    if (py == None):
        py = 1.5
    if (dtFactor == None):
        dtFactor = 0.05
    gradE = 1.0
    gradB = 2.0

    sqc = math.sqrt(sc.c)
    
    HNorm = sc.m_e*sc.c**2
    HInit = 4*HNorm
    PNorm = sc.m_e*sc.c

    E0 = sc.m_e * sc.c / sc.e
    B0 = E0 / sc.c

    p = createParticleFromPyAndH(py, HInit)
    field = createField(gradE, gradB)
    dt = dtFactor * 2 * np.pi / sqc
    t = 0

    Px = sc.m_e * p.u[0]
    Py = sc.m_e * p.u[1]
    Pz = sc.m_e * p.u[2]
    H0 = sc.c*math.sqrt((sc.m_e*sc.c)**2 + Px**2 + Py**2 + Pz**2)
    cmotion = Py**2 + Pz**2
    print(f'0 {p.x[0]} {p.x[1]} {p.x[2]} {Px/PNorm} {Py/PNorm} {Pz/PNorm} {Pz/PNorm} {H0/HNorm} {cmotion}')
    for i in range(int(20/dtFactor)):
        scheme.push(p, t, field, dt)

        Az = 0.5*B0*gradB*p.x[0]**2
        Phi = 0.5*E0*gradE*p.x[2]**2
        Px = sc.m_e * p.u[0]
        Py = sc.m_e * p.u[1]
        Pz = sc.m_e * p.u[2] + sc.e*Az
        H = sc.c*math.sqrt((sc.m_e*sc.c)**2 + Px**2 + Py**2 + (Pz - sc.e*Az)**2) + sc.e*Phi
        cmotion = (Py**2 + (Pz - sc.e*Az)**2)/sc.m_e**2
        t += dt
        print(f'{t*sqc/(2*np.pi)} {p.x[0]} {p.x[1]} {p.x[2]} {Px/PNorm} {Py/PNorm} {Pz/PNorm} {H/HNorm} {cmotion}')


def poincare(scheme: Scheme, gradE: float, gradB: float, dtFactor: float):
    if (gradE == None):
        gradE = 1.0
    if (gradB == None):
        gradB = 2.0
    if (dtFactor == None):
        dtFactor = 0.05

    sqc = math.sqrt(sc.c)

    HNorm = sc.m_e*sc.c**2
    HInit = 4*HNorm
    PNorm = sc.m_e*sc.c
        
    E0 = sc.m_e * sc.c / sc.e
    B0 = E0 / sc.c
    
    field = createField(gradE, gradB)
    for pyStep in range(20):
        PyFactor = 1.5 + 0.5/20 * pyStep

        p = createParticleFromPyAndH(PyFactor, HInit)
        dt = dtFactor / sqc
        t = 0

        prevX = p.x[2]
        prevY = p.x[0]
        prevU = p.u[0]

        for i in range(int(1000/dtFactor)):
            t = i*dt
            scheme.push(p, t, field, dt)
            if prevX*p.x[2] <= 0:
                alpha = prevX / (prevX - p.x[2])
                xm = (1-alpha)*prevY + alpha*p.x[0]
                um = (1-alpha)*prevU + alpha*p.u[0]
                
                Py = sc.m_e * um

                Ax = 0.5*B0*gradB*p.x[0]**2
                PyStar = sc.m_e * p.u[1] + sc.e*Ax
                print(f'{xm/sqc} {Py/PNorm} {PyStar/PNorm}')

            prevX = p.x[2]
            prevY = p.x[0]
            prevU = p.u[0]

def scanNt(scheme: Scheme, gradE: float, gradB: float, PyFactor: float):
    if (gradE == None):
        gradE = 1.0
    if (gradB == None):
        gradB = 2.0
    if (PyFactor == None):
        PyFactor = 1.5
        
    HNorm = sc.m_e*sc.c**2
    HInit = 4*HNorm
    PNorm = sc.m_e*sc.c
    
    E0 = sc.m_e * sc.c / sc.e
    B0 = E0 / sc.c

    field = createField(gradE, gradB)
    for Nt in makeNtRange(0, 3, 5, 2):
        dtFactor = 1/Nt        

        field = createField(gradE, gradB)

        p = createParticleFromPyAndH(PyFactor, HInit)
        dt = dtFactor / math.sqrt(sc.c)
        t = 0

        PNorm = sc.m_e*sc.c

        Az = 0.5*B0*gradB*p.x[0]**2
        Px = sc.m_e * p.u[2]
        Py = sc.m_e * p.u[0]
        Pz = sc.m_e * p.u[1] + sc.e*Az
        cmotion0 = (Py**2 + (Pz - sc.e*Az)**2)/PNorm**2
        pzErr = 0
        cmotionErr = 0
        hErr = 0
        for i in range(int(10/dtFactor)):
            t = i*dt
            scheme.push(p, t, field, dt)

            Az = 0.5*B0*gradB*p.x[0]**2
            Phi = 0.5*E0*gradE*p.x[2]**2
            Px = sc.m_e * p.u[2]
            Py = sc.m_e * p.u[0]
            Pz = sc.m_e * p.u[1] + sc.e*Az
            cmotion = (Py**2 + (Pz - sc.e*Az)**2)/PNorm**2
            H = sc.c*math.sqrt((sc.m_e*sc.c)**2 + Px**2 + Py**2 + (Pz - sc.e*Az)**2) + sc.e*Phi

            pzErr = max(pzErr, math.fabs(Pz/PNorm))
            cmotionErr = max(cmotionErr, math.fabs(cmotion - cmotion0))
            hErr = max(hErr, math.fabs(H/HInit - 1))

        print(f'{dtFactor} {pzErr} {cmotionErr} {hErr}')

def shearedfield(scheme: Scheme, variant: str, x1: float, x2: float, x3: float):
    if (variant == ''):
        variant = 'curve'
    
    match (variant):
        case 'curve':
            singleTrajectory(scheme, x1, x2, x3)
        case 'poincare':
            poincare(scheme, x1, x2, x3)
        case 'scan_nt':
            scanNt(scheme, x1, x2, x3)
        case _:
            print(f'Unknown variant: {variant} in shearedfield\n', file=stderr)
            raise ValueError(f'Unknown variant: {variant} in shearedfield')
