from interfaces import Field, Particle, Scheme, Vector
from scipy import constants as sc
import numpy as np
import math

# Fourth-order integration scheme using the Chin & Cator's CLF pusher.
# Uses Yoshida's method for fourth-order symplectic schemes applied to Lagrangian splitting of volume-preserving maps.
#
# See:
# - S. A. Chin and D. Cator, “The anatomy of Boris type solvers and the Lie operator formalism
#   for deriving large time-step magnetic field integrators,” Journal of Computational Physics 466,
#   111422 (2022)
# - H. Yoshida, “Recent Progress in the Theory and Application of Symplectic Integrators,” Celestial Mechanics and 
#   Dynamical Astronomy 56, 27–43 (1993)

gamma4 = 1/(2-2**(1/3))
gamma4P = 1 - 2*gamma4

class ChinCatorYoshida4(Scheme):
    def pushV(self, x: Vector, u: Vector, t: float, field: Field, cdt_m: float):
        E = field.E(x, t)
        B = field.B(x, t)
        bm = np.linalg.norm(B)
        bn = B/bm if bm > 0 else np.array([0.0, 0.0, 1.0])

        um = u + 0.5*cdt_m * E

        gamma_r = math.sqrt(np.sum(np.square(um))/(sc.c**2) + 1.0)
        theta_x = bm * 0.5*cdt_m/gamma_r
        # restricting the rotation angle for large time steps
        if theta_x >= 1:
            theta = -math.pi
        elif theta_x <= -1:
            theta = math.pi
        else:
            theta = -2.0 * math.asin(theta_x)

        cost = math.cos(theta)
        sint = math.sin(theta)
        # Rodrigues' rotation formula
        up = um*cost + np.cross(bn, um)*sint + bn * np.dot(bn, um)*(1-cost)

        return up  + 0.5*cdt_m * E
    
    def pushX(self, x: Vector, u: Vector, dt: float):
        gamma = math.sqrt(np.sum(np.square(u))/(sc.c**2) + 1.0)

        return x + dt*u/gamma

    def push(self, p: Particle, t: float, field: Field, dt: float):
        cmratio = p.charge * dt / p.mass
        
        # uncomment this when done testing
        x1 = self.pushX(p.x, p.u, gamma4*dt/2.0)
        u1 = self.pushV(x1, p.u, t + gamma4*dt/2.0, field, gamma4*cmratio)
        x2 = self.pushX(x1, u1, (gamma4 + gamma4P)*dt/2.0)
        u2 = self.pushV(x2, u1, t + dt/2.0, field, gamma4P*cmratio)
        x3 = self.pushX(x2, u2, (gamma4 + gamma4P)*dt/2.0)
        u3 = self.pushV(x3, u2, t + dt - gamma4*dt/2.0, field, gamma4*cmratio)
        x4 = self.pushX(x3, u3, gamma4*dt/2.0)
        
        p.u = u3
        p.x = x4

