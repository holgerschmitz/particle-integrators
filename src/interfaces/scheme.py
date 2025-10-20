from abc import ABCMeta, abstractmethod
from interfaces.vector import Vector
from interfaces.particle import Particle
from interfaces.field import Field

class Scheme(metaclass=ABCMeta):
    """
    Abstract base class for particle pushers.
    This class defines the interface for particle pushers, which are responsible for
    updating the position and velocity of particles based on the electromagnetic field.
    Each concrete implementation of this class must provide a `push` method that
    takes a particle, the current time, the electromagnetic field, and the time step
    as arguments.
    """

    @abstractmethod
    def push(self, p: Particle, t: float, field: Field, dt: float):
        """
        Update the position and velocity of the particle based on the electromagnetic field.
        Args:
            p (Particle): The particle to be updated.
            t (float): The current time.
            field (Field): The electromagnetic field affecting the particle.
            dt (float): The time step for the update.
        """
        pass
    