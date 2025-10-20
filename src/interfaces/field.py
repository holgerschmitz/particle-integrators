from abc import ABCMeta, abstractmethod
from interfaces.vector import Vector

class Field(metaclass=ABCMeta):
    """
    Abstract base class for electromagnetic fields.
    This class defines the interface for electromagnetic fields, requiring
    implementations to provide methods for calculating the electric and magnetic
    fields at a given position and time.
    """

    @abstractmethod
    def E(self, x: Vector, t: float) -> Vector:
        pass

    @abstractmethod
    def B(self, x: Vector, t: float) -> Vector:
        pass

    