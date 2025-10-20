from interfaces import Field, Vector
from numpy.typing import ArrayLike
import numpy as np

# Constant electromagnetic field.

class ConstantField(Field):
    def __init__(self, E: ArrayLike, B: ArrayLike):
        self.EField = np.array(E)
        self.BField = np.array(B)

    def E(self, x: Vector, t: float) -> Vector:
        return self.EField

    def B(self, x: Vector, t: float) -> Vector:
        return self.BField
