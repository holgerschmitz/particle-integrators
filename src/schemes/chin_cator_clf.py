from interfaces import Field, Particle, Scheme
from scipy import constants as sc
import numpy as np
import math

# Chin-Cator CLF integration scheme.
# Uses Rodrigues' rotation formula to perform the rotation.
# 
# See:
# - S. A. Chin and D. Cator, “The anatomy of Boris type solvers and the Lie operator formalism
#   for deriving large time-step magnetic field integrators,” Journal of Computational Physics 466,
#   111422 (2022)

class ChinCatorCLF(Scheme):
    def push(self, p: Particle, t: float, field: Field, dt: float):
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
        theta_x = bm * cdt_2m/gamma_r
        # restricting the rotation angle for large time steps
        if theta_x >= 1:
            theta = - math.pi
        elif theta_x <= -1:
            theta = math.pi
        else:
            theta = -2.0 * math.asin(theta_x)

        cost = math.cos(theta)
        sint = math.sin(theta)
        # Rodrigues' rotation formula
        up = um*cost + np.cross(bn, um)*sint + bn * np.dot(bn, um)*(1-cost)

        p.u = up  + cdt_2m * E

        gamma = p.gamma()

        p.x = p.x + 0.5*dt/gamma * p.u


