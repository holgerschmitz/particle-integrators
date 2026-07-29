# Relativistic Particle Integrators

A small Python test suite for comparing relativistic particle pushers used in
Particle-in-Cell (PIC) plasma simulations.

This repository accompanies the paper:

> Holger Schmitz,  
> **An Overview of Relativistic Particle Pushers and their Extension to Arbitrary Order Accuracy**,  
> accepted for publication in *Journal of Scientific Computing*, 2026.  
> arXiv: https://arxiv.org/abs/2603.06509

The purpose of this repository is not to provide a full PIC code. It is a
compact, inspectable test bed for studying how different relativistic particle
integration schemes behave under controlled electromagnetic field
configurations.

## Purpose of this repository

Relativistic particle pushers are a small but critical component of kinetic
plasma simulation codes. Their behaviour affects orbit accuracy, long-time
stability, conservation properties, and the interpretation of Particle-in-Cell
simulation results.

This repository provides a common interface for testing several explicit and
implicit particle pushers on the same set of benchmark problems. It is intended
for:

- reproducing and exploring the examples discussed in the paper;
- comparing second-order and fourth-order variants of common pushers;
- testing particle trajectories in controlled electromagnetic fields;
- understanding implementation details that are often hidden inside larger PIC
  codes;
- serving as a reference implementation for algorithmic experimentation.

## Implemented particle pushers

The command-line tool currently exposes the following pushers:

| CLI name | Method |
| --- | --- |
| `boris` | Classical Boris pusher |
| `boris-exact` | Boris-type splitting with exact magnetic rotation |
| `higuera-cary` | Higuera–Cary pusher |
| `vay` | Vay pusher |
| `chin-cator` | Chin–Cator scheme |
| `chin-cator-y4` | Fourth-order Yoshida composition of Chin–Cator |
| `boris-y4` | Fourth-order Yoshida composition of Boris |
| `boris-yr4` | Fourth-order Yoshida composition using exact magnetic rotation |
| `hg-y4` | Fourth-order Yoshida composition of Higuera–Cary |
| `feili` | Fei Li relativistic pusher |
| `feili-lf` | Leapfrog variant of the Fei Li pusher |
| `gordon` | Gordon–Hafizi pusher |
| `gordon-2nd` | Second-order Gordon–Hafizi variant |
| `zhouzhang` | Zhou–Zhang pusher |
| `ripperda` | Ripperda implicit midpoint pusher |

The fourth-order methods are included to explore the high-order extensions
discussed in the accompanying paper.

## Test problems

The following test cases are available:

| CLI name | Test case | Purpose |
| --- | --- | --- |
| `gyro` | Uniform magnetic field gyromotion | Basic cyclotron motion and phase accuracy |
| `planewave` | Electromagnetic plane wave | Relativistic motion in a laser-like field |
| `exb` | Constant crossed electric and magnetic fields | Drift behaviour in an `E × B` configuration |
| `exb-gyration` | Crossed field with gyration | Combined drift and Larmor motion |
| `sheared` | Sheared field configuration | Behaviour in spatially varying fields |
| `oscillating-ez` | Oscillating longitudinal electric field | Response to time-dependent acceleration |
| `magnetic-bottle` | Magnetic bottle field | Long-time behaviour in a non-uniform magnetic field |

The tests are deliberately small. They are intended to make numerical behaviour
visible rather than to model a full plasma system.

## Repository structure

```text
src/
  borislaser.py        Command-line driver

  schemes/             Particle pusher implementations
    boris.py
    boris_exact_rotation.py
    boris_yoshida4.py
    boris_exact_yoshida4.py
    higuera_cary.py
    hg_yoshida4.py
    vay.py
    chin_cator_clf.py
    chin_cator_yoshida4.py
    fei_li_rel.py
    gordon_hafizi.py
    zhou_zhang.py
    ripperda.py

  tests/               Benchmark field configurations
    gyromotion.py
    planewave.py
    ecrossb.py
    ecrossb_gyration.py
    shearedfield.py
    oscillating_ez.py
    magnetic_bottle.py

  fields/              Field definitions
  interfaces/          Common pusher and test interfaces
  util/                Shared numerical utilities
