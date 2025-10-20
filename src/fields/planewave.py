from interfaces import Field, Vector
from numpy.typing import ArrayLike

import numpy as np

# Represents a plane wave electromagnetic field with specified electric and magnetic fields,
# wave vector, and angular frequency. The electric and magnetic fields oscillate in time
# according to the wave vector and angular frequency.
# The electric field is given by:
# E(x, t) = E0 * cos(k . x - omega * t)
# B(x, t) = B0 * cos(k . x - omega * t)
# where E0 and B0 are constant vectors, k is the wave vector, and omega is the angular frequency.

class PlaneWaveField(Field):
    def __init__(self, E0: ArrayLike, B0: ArrayLike, k: ArrayLike, omega: float):
        self.EField = np.array(E0)
        self.BField = np.array(B0)
        self.k = np.array(k)
        self.omega = omega

    def E(self, x: Vector, t: float) -> Vector:
        return self.EField * np.cos(np.dot(self.k, x) - self.omega * t)

    def B(self, x: Vector, t: float) -> Vector:
        return self.BField * np.cos(np.dot(self.k, x) - self.omega * t )
