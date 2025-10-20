from interfaces import Field, Particle, Scheme, Vector
from scipy import constants as sc
import numpy as np
import math

# Fourth-order integration scheme using the Boris pusher with exact rotation of the velocity vector in the magnetic field.
# Uses Yoshida's method for fourth-order symplectic schemes applied to Lagrangian splitting of volume-preserving maps.
#
# See:
# - H. Yoshida, “Recent Progress in the Theory and Application of Symplectic Integrators,” Celestial Mechanics and 
#   Dynamical Astronomy 56, 27–43 (1993)

gamma4 = 1/(2-2**(1/3))
gamma4P = 1 - 2*gamma4

def translate(u: Vector, E: Vector, cdt_m: float):
    return u + E*cdt_m

def rotate(u: Vector, bn: Vector, bm: float, cdt_m: float):
    gamma_r = math.sqrt(np.sum(np.square(u))/(sc.c**2) + 1.0)
    theta = - bm * cdt_m/gamma_r

    cost = math.cos(theta)
    sint = math.sin(theta)
    # Rodrigues' rotation formula
    return u*cost + np.cross(bn, u)*sint + bn * np.dot(bn, u)*(1-cost)

class BorisExactYoshida4(Scheme):
    def pushV(self, x: Vector, u: Vector, t: float, field: Field, cdt_m: float):
        E = field.E(x, t)
        B = field.B(x, t)
        bm = np.linalg.norm(B)
        bn = B/bm if bm > 0 else np.array([0.0, 0.0, 1.0])

        u1 = translate(u, E, 0.5 * cdt_m)
        u2 = rotate(u1, bn, bm, cdt_m)
        u3 = translate(u2, E, 0.5*cdt_m)

        return u3
    
    def pushX(self, x: Vector, u: Vector, dt: float):
        gamma = math.sqrt(np.sum(np.square(u))/(sc.c**2) + 1.0)

        return x + dt*u/gamma

    def push(self, p: Particle, t: float, field: Field, dt: float):
        cdt_m = p.charge * dt / p.mass
        x1 = self.pushX(p.x, p.u, gamma4*dt/2.0)
        u1 = self.pushV(x1, p.u, t + gamma4*dt/2.0, field, gamma4*cdt_m)
        x2 = self.pushX(x1, u1, (gamma4 + gamma4P)*dt/2.0)
        u2 = self.pushV(x2, u1, t + dt/2.0, field, gamma4P*cdt_m)
        x3 = self.pushX(x2, u2, (gamma4 + gamma4P)*dt/2.0)
        u3 = self.pushV(x3, u2, t + dt - gamma4*dt/2.0, field, gamma4*cdt_m)
        x4 = self.pushX(x3, u3, gamma4*dt/2.0)
        
        p.u = u3
        p.x = x4

