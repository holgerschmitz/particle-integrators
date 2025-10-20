from interfaces import Field, Vector
from numpy.typing import ArrayLike

import numpy as np

# Electric and magnetic fields with linear spatial dependence.
# The electric and magnetic fields are defined as linear functions of position, given by the formula:
# E(x, t) = E0 * (gradE . x)
# B(x, t) = B0 * (gradB . x)
# where E0 and B0 are constant vectors, and gradE and gradB are the gradients
# of the electric and magnetic fields, respectively.

class LinearField(Field):
    def __init__(self, E0: ArrayLike, gradE: ArrayLike, B0: ArrayLike, gradB: ArrayLike):
        self.EField = np.array(E0)
        self.gradEField = np.array(gradE)
        self.BField = np.array(B0)
        self.gradBField = np.array(gradB)

    def E(self, x: Vector, t: float) -> Vector:
        return self.EField * np.dot(self.gradEField, x) 

    def B(self, x: Vector, t: float) -> Vector:
        return self.BField * np.dot(self.gradBField, x) 
