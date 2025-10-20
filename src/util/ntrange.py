def makeNtRange(start: int, stop: int, stepsize: int = 5, min: int = 5) -> range:
    """
    Create a range of Nt values for numerical simulations.
    The range starts at 10^start and goes up to 10^stop, with a step size of stepsize.
    The step size applies to the first power of ten, and for subsequent powers of ten,
    the step size is adjusted based on the current factor. The step size is at least 1.
    A minimum value can be specified to filter out smaller values.
    Args:
        start (int): The starting exponent for the range (10^start).
        stop (int): The stopping exponent for the range (10^stop).
        stepsize (int): The step size for the first range, default is 5.
        min (int): The minimum value to include in the range, default is 5.
    """
    ntRange = []
    factor = 10**start
    for _ in range(start, stop):
        ssize = stepsize if factor >=10 else 10
        ntRange += [factor*i//10 for i in range(10, 100, ssize)]
        factor *= 10
    ntRange += [factor]
    return [i for i in ntRange if i >= min]