from interfaces import Field, Vector
from numpy.typing import ArrayLike

import numpy as np

# Represents an oscillating electric field with a constant magnetic field.
# The electric field oscillates in time, while the magnetic field remains constant.
# The electric field is given by:
# E(x, t) = E0 * cos(omega * t)
# The magnetic field is given by:
# B(x, t) = B0
# where E0 and B0 are constant vectors, and omega is the angular frequency of the oscillation.

class OscillatingEField(Field):
    def __init__(self, E0: ArrayLike, B0: ArrayLike, omega: float):
        self.EField = np.array(E0)
        self.BField = np.array(B0)
        self.omega = omega

    def E(self, x: Vector, t: float) -> Vector:
        return self.EField * np.cos(self.omega * t)

    def B(self, x: Vector, t: float) -> Vector:
        return self.BField