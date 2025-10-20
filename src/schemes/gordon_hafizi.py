from interfaces import Field, Particle, Scheme
from scipy import constants as sc
import numpy as np

# Special unitary particle pusher by Gordon and Hafizi (2012)
# Provides two variants, using the exact translation operator Lambda (equation 9) or 
# a second order approximation (equation 19).
# In both cases, the proper time step is estimated to second order in dt using equation 24.
# Position and velocity updates are leapfrogged.
#
# See:
# - D. Gordon and B. Hafizi, “Special unitary particle pusher for extreme fields,” Computer Physics
#   Communications 258, 107628 (2021)

pauliSigma = np.array([
    [[1,  0 ], [ 0 , 1]],
    [[0,  1 ], [ 1 , 0]],
    [[0, -1j], [ 1j, 0]],
    [[1,  0 ], [ 0 ,-1]]
])

class GordonHafizi(Scheme):
    def __init__(self, secondOrder: bool = False):
        self.secondOrder = secondOrder;
    
    def push(self, p: Particle, t: float, field: Field, dt: float):
        c_m = p.charge / p.mass
        gamma = p.gamma()
        u = p.u / sc.c

        # Initial half-step for the leapfrog scheme
        # Set lf flag on the particle to prevent doing this more than once
        if (not p.lf):
            p.lf = True
            E = c_m*field.E(p.x, t)/sc.c
            B = c_m*field.B(p.x, t)
            ds = dt/gamma - dt**2 * np.dot(E, u)/(2*gamma**3) # up to second order
            p.x = p.x + 0.5*ds.real * p.u

        # The electric and magnetic fields at the estimated half step
        E = c_m*field.E(p.x, t + 0.5*dt)/sc.c
        B = c_m*field.B(p.x, t + 0.5*dt)

        ds = dt/gamma - dt**2 * np.dot(E, u)/(2*gamma**3) # up to second order

        Om = (E + 1j*B)/2
        OmSc = np.sqrt(np.sum(np.square(Om))) # note that Om is complex and this is not the norm
        Psi = Om*ds
        if (self.secondOrder):
            Psi2 = np.sum(np.square(Psi))
            SigPsi = Psi[0]*pauliSigma[1] + Psi[1]*pauliSigma[2] + Psi[2]*pauliSigma[3]
            Lam = np.matrix((pauliSigma[0]*(1 + Psi2/4) + SigPsi) / (1 - Psi2/4))
        elif np.abs(OmSc) < 1e-8 * np.sum(np.square(np.abs(Om))):
            # Sepcial case when both fields are perpendicular and equal in magnitude (vacuum wave)
            SigPsi = Psi[0]*pauliSigma[1] + Psi[1]*pauliSigma[2] + Psi[2]*pauliSigma[3]
            Lam = np.matrix(pauliSigma[0] + SigPsi)
        else:
            om = Om / OmSc if OmSc != 0.0 else np.array([0, 0, 0])
            S1 = pauliSigma[0]
            S2 = om[0]*pauliSigma[1] + om[1]*pauliSigma[2] + om[2]*pauliSigma[3]
            Lam = np.matrix(S1 * np.cosh(OmSc*ds) + S2 * np.sinh(OmSc*ds))

        zeta = np.array([
            [gamma + u[2],     u[0] - 1j*u[1]],
            [u[0] + 1j*u[1], gamma - u[2]]
        ])

        zetaNew = np.matmul(Lam, np.matmul(zeta, Lam.getH()))

        p.u = sc.c * np.array([
            np.trace(np.matmul(pauliSigma[1], zetaNew)),
            np.trace(np.matmul(pauliSigma[2], zetaNew)),
            np.trace(np.matmul(pauliSigma[3], zetaNew)),
        ]).real / 2

        p.x = p.x + p.u * ds.real

