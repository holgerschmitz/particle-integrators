from typing import Tuple
from numpy.typing import ArrayLike

import numpy as np
import math
from scipy import constants as sc
class Particle:
    """
    Represents a particle with position, velocity, charge, and mass.
    This class provides methods to calculate the Lorentz factor and the relativistic
    velocity of the particle.

    Attributes:
        x (np.ndarray): Position of the particle in 3D space.
        u (np.ndarray): Velocity of the particle in 3D space.
        charge (float): Electric charge of the particle.
        mass (float): Mass of the particle.
        lf (bool): Flag used by some pushers to indicate that an initial leapfrog
                   half time step has been performed.
    """
    def __init__(self, x: ArrayLike = [0,0,0], u: ArrayLike = [0,0,0], charge: float = 1.0, mass: float = 1.0) -> None:
        """
        Initializes the particle with position, velocity, charge, and mass.
        Args:
            x (ArrayLike): Initial position of the particle.
            u (ArrayLike): Initial velocity of the particle.
            charge (float): Electric charge of the particle.
            mass (float): Mass of the particle.
        """
        self.x = np.array(x)
        self.u = np.array(u)
        self.charge = charge
        self.mass = mass
        self.lf = False

    def gamma(self) -> float:
        """
        Calculates the Lorentz factor of the particle.
        The Lorentz factor is defined as:
        gamma = sqrt(u**2/c**2 + 1)
        where u is the relativistic velocity of the particle and c is the
        speed of light.
        
        Returns:
            float: The Lorentz factor of the particle.
        """
        return math.sqrt(np.sum(np.square(self.u))/(sc.c**2) + 1)