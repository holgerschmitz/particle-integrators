from interfaces import Field, Particle, Scheme
from scipy import constants as sc
import numpy as np
import math

# Boris pusher with exact rotation step of the velocity vector in the magnetic field.
# Uses Rodrigues' rotation formula to perform the rotation.
#
# See e.g.:
# - J. P. Boris, “Relativistic plasma simulation-optimization of a hybrid code,” in Proceedings of the
#     Fourth Conference on the Numerical Simulation of Plasmas, Vol. 3 (Naval Research Laboratory,
#     Washington, DC, 1970) p. 67
# - S. Zenitani and T. Umeda, “On the Boris solver in particle-in-cell simulation,” Physics of Plas-
#     mas 25, 112110 (2018)


class BorisExactRotation(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
        # charge over mass ratio for half a time step
        cdt_2m = 0.5 * p.charge * dt / p.mass

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u

        # The electric and magnetic fields at the half step
        E = field.E(p.x, t + 0.5*dt)
        B = field.B(p.x, t + 0.5*dt)
        bm = np.linalg.norm(B)
        bn = B/bm if bm > 0 else np.array([0.0, 0.0, 1.0])

        um = p.u + cdt_2m * E

        gamma_r = math.sqrt(np.sum(np.square(um))/(sc.c**2) + 1.0)
        theta = -2.0 * bm * cdt_2m/gamma_r

        cost = math.cos(theta)
        sint = math.sin(theta)

        # Rodrigues' rotation formula
        up = um*cost + np.cross(bn, um)*sint + bn * np.dot(bn, um)*(1-cost)

        p.u = up  + cdt_2m * E

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u


