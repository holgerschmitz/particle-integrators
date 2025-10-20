from interfaces import Field, Vector
import numpy as np

# Implements the magnetic bottle field described in 
#   B. Ripperda, F. Bacchini, J. Teunissen, C. Xia, O. Porth, L. Sironi, G. Lapenta, and R. Keppens,
#   “A Comprehensive Comparison of Relativistic Particle Integrators,” The Astrophysical Journal
#   Supplement Series 235, 21 (2018), Section 3.2.1
#
# The magnetic field is given by:
# B = (B_x, B_y, B_z) where:
# B_x = -B_0 * x * z / (L^2)
# B_y = -B_0 * y * z / (L^2)
# B_z = B_0 * (1 - z^2 / (L^2))
#
# This field has zero divergence and zero curl.
# The electric field is zero everywhere.

class MagneticBottleField(Field):
    def __init__(self, B0: float, L: float):
        self.B0 = B0
        self.L = L
        self.L2 = L * L  # Store L^2 for efficiency

    def E(self, x: Vector, t: float) -> Vector:
        return np.array([0.0, 0.0, 0.0])

    def B(self, x: Vector, t: float) -> Vector:
        # Unpack components
        x_pos, y_pos, z_pos = x[0], x[1], x[2]
        
        # Calculate field components
        B_x = -self.B0 * x_pos * z_pos / self.L2
        B_y = -self.B0 * y_pos * z_pos / self.L2
        B_z = self.B0 * (1 + z_pos**2 / self.L2)
        
        return np.array([B_x, B_y, B_z])
