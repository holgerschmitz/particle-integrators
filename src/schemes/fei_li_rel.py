from interfaces import Field, Particle, Scheme
from scipy import constants as sc
from scipy import optimize as so
import numpy as np
import math

# Relativistic particle pusher by Fei Li et al (2021) with exact solution of the position and velocity
# Uses the analytical solution of the Lorentz force equation in constant and uniform electric and magnetic fields
# expressed in the particle's proper time.
#
# See:
# - F. Li, V. K. Decyk, K. G. Miller, A. Tableman, F. S. Tsung, M. Vranic, R. A. Fonseca, and
#   W. B. Mori, “Accurately simulating nine-dimensional phase space of relativistic particles in
#   strong fields,” Journal of Computational Physics 438, 110367 (2021).

class FeiLiExact(Scheme):
    def __init__(self, leapfrog: bool = False):
        self.leapfrog = leapfrog

    def push(self, p: Particle, t: float, field: Field, dt: float):
        c_m = p.charge / p.mass
        gamma = p.gamma()

        # Initial half-step for the leapfrog scheme
        # Set lf flag on the particle to prevent doing this more than once
        if (self.leapfrog):
            if (not p.lf):
                p.lf = True
                p.x = p.x + 0.5*dt/gamma * p.u
            # The electric and magnetic fields at the estimated half step
            E = c_m * field.E(p.x, t + 0.5*dt) / sc.c
            B = c_m * field.B(p.x, t + 0.5*dt)
        else:
            E = c_m * field.E(p.x, t) / sc.c
            B = c_m * field.B(p.x, t)
        
        # This is not optimised for speed, but follows the equations in the paper closely
        u4 = np.array([gamma*sc.c, p.u[0], p.u[1], p.u[2]])
        F = np.array([
            [0   , E[0], E[1], E[2]], 
            [E[0], 0   , B[2],-B[1]],
            [E[1],-B[2], 0   , B[0]],
            [E[2], B[1],-B[0], 0   ]
        ])
        F2 = np.matmul(F, F)

        Id = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        E2 = np.sum(np.square(E))
        B2 = np.sum(np.square(B))
        I1 = E2 - B2
        I2 = np.dot(E, B)
        a = math.sqrt(I1**2 + 4*I2**2)
        kappa = math.sqrt(max(0.5*(a + I1), 0))
        om    = math.sqrt(max(0.5*(a - I1), 0))

        pd = kappa**2 + om**2
        # Special case when both fields are zero
        if (E2 + B2 != 0):
            # Special case when both fields are perpendicular and equal in magnitude (vacuum wave)
            if (pd >= 1e-8*(E2 + B2)):
                Pkappa = (   om**2 * Id + F2)/pd
                Pom    = (kappa**2 * Id - F2)/pd
                ukappa = np.matmul(Pkappa, u4)
                uom = np.matmul(Pom, u4)

                Fukappa = np.matmul(F, ukappa)
                Fuom = np.matmul(F, uom)
                
                # This is the published version of equation 2.14 in the paper. However, it does not
                # give exact results when the velocity has a component along the magnetic field.
                # deltaT = lambda tau : dt*sc.c - tau * ( \
                #   ukappa[0] * np.sinc(1j*kappa*tau / np.pi) + uom[0] * np.sinc(om*tau / np.pi) \
                #   + 0.5*np.dot(p.u, E) * tau * (np.sinc(0.5j*kappa*tau / np.pi)**2 + np.sinc(0.5*om*tau / np.pi)**2) \
                # ).real

                # The implicit equation for tau can be derived directly from the time-component of equations 2.11 and 2.12
                # in the paper.
                deltaT = lambda tau : dt*sc.c - tau * ( \
                  ukappa[0] * np.sinc(1j*kappa*tau / np.pi) + uom[0] * np.sinc(om*tau / np.pi) \
                  + 0.5 * tau * (Fukappa[0]*np.sinc(0.5j*kappa*tau / np.pi)**2 + Fuom[0]*np.sinc(0.5*om*tau / np.pi)**2) \
                ).real

                dTau = so.newton(deltaT, x0 = dt/gamma, x1 = dt, rtol=1e-13) if gamma > 1 else dt

                ukappaNew = ukappa * np.cosh(kappa*dTau) + Fukappa * dTau * np.sinc(1j*kappa*dTau / np.pi)
                uomNew = uom * np.cos(om*dTau) + Fuom * dTau * np.sinc(om*dTau / np.pi)
                uNew = (ukappaNew + uomNew).real
            
                dXkappa = dTau * (ukappa * np.sinc(1j*kappa*dTau / np.pi) + 0.5*Fukappa * dTau * np.sinc(0.5j*kappa*dTau / np.pi)**2)
                dXom = dTau * (uom * np.sinc(om*dTau / np.pi) + 0.5*Fuom * dTau * np.sinc(0.5*om*dTau / np.pi)**2)
                dxNew = (dXkappa + dXom).real
            else:
                # The paper does not give any expression for dTau in this case
                # Here I used the time-component of the Taylor expansion in equation 2.16
                F3 = np.matmul(F, F2)

                deltaTSeries = lambda tau : dt*sc.c - tau * ( \
                  u4 + np.matmul(F, u4)*tau / 2.0 + np.matmul(F2, u4)*tau**2 / 6.0 + np.matmul(F3, u4)*tau**3 / 24.0 \
                )[0].real
                dTau = so.newton(deltaTSeries, x0 = dt/gamma, x1 = dt, tol=1e-13) if gamma > 1 else dt

                uNew = u4 + np.matmul(F, u4)*dTau + np.matmul(F2, u4)*dTau**2 / 2.0 + np.matmul(F3, u4)*dTau**3 / 6.0
                dxNew = u4*dTau + np.matmul(F, u4)*dTau**2 / 2.0 + np.matmul(F2, u4)*dTau**3 / 6.0 + np.matmul(F3, u4)*dTau**4 / 24.0
        
            p.u = np.array([uNew[i+1] for i in range(3)])
        else:
            dxNew = np.insert(dt/gamma * p.u, 0, 0)

        if (self.leapfrog):
            p.x = p.x + dt/p.gamma() * p.u
        else:
            p.x = np.array([p.x[i] + dxNew[i+1] for i in range(3)])

