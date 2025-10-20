from interfaces import Field, Particle, Scheme
from scipy import constants as sc
import numpy as np
import math

# Higuera-Cary pusher.
#
# See:
# - A. V. Higuera and J. R. Cary, “Structure-preserving second-order integration of relativistic
#   charged particle trajectories in electromagnetic fields,” Physics of Plasmas 24, 052104 (2017)


class HigueraCary(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
        # charge over mass ratio for half a time step
        cdt_2m = 0.5 * p.charge * dt / p.mass

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u

        # The electric and magnetic fields at the half step
        E = field.E(p.x, t + 0.5*dt)
        B = field.B(p.x, t + 0.5*dt)

        beta = cdt_2m * B
        epsilon = cdt_2m * E

        um = p.u + epsilon

        gamma_m_sq = np.sum(np.square(um))/(sc.c**2) + 1.0
        beta_sq = np.sum(np.square(beta))
        gmb = gamma_m_sq - beta_sq
        gamma_r = math.sqrt(0.5*(
            gmb + math.sqrt(
                gmb**2 + 4*(beta_sq + np.dot(beta, um/sc.c)**2)
            )
        ))

        tau = B * cdt_2m/gamma_r

        u_prime = um + np.cross(um, tau)
        up = um + 2*np.cross(u_prime, tau)/(np.sum(np.square(tau)) + 1.0)

        p.u = up  + epsilon

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u


