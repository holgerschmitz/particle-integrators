from interfaces import Field, Particle, Scheme, Vector
from scipy import constants as sc
import numpy as np
import math

# Fourth-order integration scheme using the Higuera-Cary pusher.
# Uses Yoshida's method for fourth-order symplectic schemes applied to Lagrangian splitting of volume-preserving maps.
#
# See:
# - A. V. Higuera and J. R. Cary, “Structure-preserving second-order integration of relativistic
#   charged particle trajectories in electromagnetic fields,” Physics of Plasmas 24, 052104 (2017)
# - H. Yoshida, “Recent Progress in the Theory and Application of Symplectic Integrators,” Celestial Mechanics and 
#   Dynamical Astronomy 56, 27–43 (1993)

gamma4 = 1/(2-2**(1/3))
gamma4P = 1 - 2*gamma4

class HGYoshida4(Scheme):
    def pushV(self, x: Vector, u: Vector, t: float, field: Field, cmr: float):
        cdt_2m = 0.5*cmr
        E = field.E(x, t)
        B = field.B(x, t)
        
        beta = cdt_2m * B
        epsilon = cdt_2m * E

        um = u + epsilon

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

        return up  + epsilon
    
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

