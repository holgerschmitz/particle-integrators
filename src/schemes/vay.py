from interfaces import Field, Particle, Scheme, Vector
from scipy import constants as sc
import numpy as np

# Vay pusher
#
# See:
# - J.-L. Vay, “Simulation of beams or plasmas crossing at relativistic velocity,” Physics of Plasmas
#   15, 056701 (2008)

class Vay(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
        cdt_2m = 0.5*p.charge * dt / p.mass

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u

        # The electric and magnetic fields at the half step
        E = field.E(p.x, t + 0.5*dt)
        B = field.B(p.x, t + 0.5*dt)

        vi = p.u/gamma
        up = p.u + cdt_2m * (2*E + np.cross(vi, B))
        tau = cdt_2m * B
        ustar = np.dot(up, tau)/sc.c
        gamma_p_sq = 1 + np.dot(up,up)/sc.c**2
        sigma = gamma_p_sq - tau**2
        gamma_ip = np.sqrt(0.5*(sigma + np.sqrt(sigma**2 + 4*(tau**2 + ustar**2))))
        tt = tau/gamma_ip
        s = 1/(1+np.dot(tt,tt))

        p.u = s * ( up + np.dot(up, tt)*tt + np.cross(up, tt) )

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u


