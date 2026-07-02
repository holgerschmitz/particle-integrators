from interfaces import Field, Particle, Scheme
from scipy import constants as sc
from scipy import optimize as so
import numpy as np
import math

# Zhou & Zhang pusher.
#
# See:
# - X.-R. Zhou and L. Zhang, “An unconditionally-stable well-posed relativistic particle pusher,”
#   Computer Physics Communications 302, 109263 (2024).

class ZhouZhang(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
        gamma = p.gamma()
        cmratio = p.charge / p.mass

        x = p.x + 0.5*dt/gamma * p.u
        
        # The electric and magnetic fields at the estimated half step
        E = cmratio*field.E(x, t + 0.5*dt) / sc.c
        B = cmratio*field.B(x, t + 0.5*dt)

        E2 = np.sum(np.square(E))
        B2 = np.sum(np.square(B))
        I1 = E2 - B2
        I2 = np.dot(E, B)
        Bu = np.dot(B, p.u)/sc.c
        BxE = np.cross(B, E)

        # tauMax is given by equation 18 (three cases)
        tauMax = dt/(gamma + 1)

        if I2 != 0:
          a = math.sqrt(I1**2 + 4*I2**2)
          tauMax = min(math.sqrt(2/(a + I1)), tauMax)
        elif I1 > 0:
           tauMax = min(math.sqrt(1/I1), tauMax)

        uE = 2*p.u + sc.c*E*dt

        # equation 17
        deltaT = lambda tau : (2*I2*Bu + I2**2 * dt)*tau**4 \
          + 2*(np.dot(p.u, BxE)/sc.c + B2*gamma)*tau**3 \
          + (2*np.dot(E,p.u)/sc.c + I1*dt)*tau**2 \
          + 2*gamma*tau - dt

        dTau = so.newton(deltaT, x0 = 0, x1 = tauMax, rtol=1e-13)
        
        # equation 11 (or 60) using 61
        uNew = (uE + dTau*np.cross(uE, B) + dTau**2 * np.matmul(np.outer(B,B), uE))/(1 + dTau**2 * B2) - p.u

        p.x = p.x + dTau*(p.u + uNew)
        p.u = uNew
            
        
        

