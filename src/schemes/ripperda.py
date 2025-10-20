from sys import stderr
from interfaces import Field, Particle, Scheme
import numpy as np
from scipy import constants as sc
import math

# Ripperda et al. implicit midpoint pusher.
#
# See:
# - B. Ripperda, F. Bacchini, J. Teunissen, C. Xia, O. Porth, L. Sironi, G. Lapenta, and R. Keppens,
#   “A Comprehensive Comparison of Relativistic Particle Integrators,” The Astrophysical Journal
#   Supplement Series 235, 21 (2018)


class RipperdaImplicitMidpoint(Scheme):
    def __init__(self,
                 tol: float = 1.0e-12,
                 max_iter: int = 25) -> None:
        self.tol = tol
        self.max_iter = max_iter

    def push(self, p: Particle, t: float, field: Field, dt: float) -> None:
        qmdt = p.charge * dt / p.mass

        # values at step n
        u_n = p.u
        gamma_n = p.gamma()

        # Iteration for u_new
        u_new = u_n.copy() # initial guess
        for _ in range(self.max_iter):
            gamma_new = math.sqrt(np.dot(u_new, u_new) / sc.c**2 + 1.0)

            v_bar = (u_new + u_n)/(gamma_new + gamma_n)
            x_mid = p.x + 0.5 * dt * v_bar

            E_mid = field.E(x_mid, t + 0.5 * dt)
            B_mid = field.B(x_mid, t + 0.5 * dt)

            F = u_new - u_n - qmdt * (E_mid + np.cross(v_bar, B_mid))

            # Jacobian J = dF/du_new
            A = (gamma_new + gamma_n)**2 * gamma_new * sc.c**2
            S = (gamma_new + gamma_n)
            J = np.eye(3) + qmdt/A * np.outer(np.cross((u_new + u_n), B_mid), u_new) \
                + qmdt/S * np.array([
                    [0, -B_mid[2], B_mid[1]],
                    [B_mid[2], 0, -B_mid[0]],
                    [-B_mid[1], B_mid[0], 0]
                ])

            # linear solve  J Δu = −F
            try:
                delta_u = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Very unlikely; fall back to steepest-descent step
                delta_u = -F

            u_new += delta_u

            if np.linalg.norm(delta_u) <= self.tol * np.linalg.norm(u_new):
                break
        else:
            print("Warning: Ripperda implicit midpoint pusher did not converge.", file=stderr)

        # update particle
        gamma_new = math.sqrt(np.dot(u_new, u_new) / sc.c**2 + 1.0)
        v_bar = v_bar = (u_new + u_n)/(gamma_new + gamma_n)

        p.u = u_new
        p.x = p.x + dt * v_bar
