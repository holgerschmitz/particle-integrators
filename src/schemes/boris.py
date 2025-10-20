from interfaces import Field, Particle, Scheme
from scipy import constants as sc
import numpy as np
import math

# Standard Boris pusher.
#
# See:
# - J. P. Boris, “Relativistic plasma simulation-optimization of a hybrid code,” in Proceedings of the
#     Fourth Conference on the Numerical Simulation of Plasmas, Vol. 3 (Naval Research Laboratory,
#     Washington, DC, 1970) p. 67


class Boris(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
        # charge over mass ratio for half a time step
        cdt_2m = 0.5 * p.charge * dt / p.mass

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u

        # The electric and magnetic fields at the half step
        E = field.E(p.x, t + 0.5*dt)
        B = field.B(p.x, t + 0.5*dt)

        um = p.u + cdt_2m * E

        gamma_r = math.sqrt(np.sum(np.square(um))/(sc.c**2) + 1.0)

        tau = B * cdt_2m/gamma_r

        u_prime = um + np.cross(um, tau)
        up = um + 2*np.cross(u_prime, tau)/(np.sum(np.square(tau)) + 1.0)

        p.u = up  + cdt_2m * E

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u


