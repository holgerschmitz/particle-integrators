#!/usr/bin/env python3
import argparse
from schemes import *
import tests

parser = argparse.ArgumentParser(
    description='''
Test tool to evaluate the trajectories of particles using different pushers under a variety of field configurations
''',
    formatter_class=argparse.RawDescriptionHelpFormatter)

pushers = [
    'boris',          # classic Boris scheme
    'boris-exact',    # splitting like Boris but using the exact rotation of v in the magnetic field
    'higuera-cary',   # Higuera-Cary scheme (Higuera & Cary 2017)
    'vay',            # Vay scheme (Vay 2008)
    'chin-cator',     # Chin & Cator scheme CLF (Chin & Cator 2009)
    'chin-cator-y4',
    'boris-yr4',
    'boris-y4',
    'hg-y4',
    'feili',
    'feili-lf',
    'gordon',
    'gordon-2nd',
    'zhouzhang',
    'ripperda'
]

testcases = [
    'gyro', 
    'planewave', 
    'exb-gyration',    # particle in a constant ExB field with initial velocity perpendicular to B
    'exb',
    'sheared',
    'oscillating-ez',  # particle in B_z field with oscillating E_z
    'magnetic-bottle'  # particle in a magnetic bottle field (Ripperda et al. 2018)
]

parser.add_argument('-p', '--pusher', help='The particle pusher', choices=pushers, default='boris')
parser.add_argument('-t', '--test', help='The test case to run', choices=testcases, default='gyro')
parser.add_argument('-v', '--variant', help='Test case dependend variant', default='')
parser.add_argument('--x1', help='Optional parameter 1', type=float, default=None)
parser.add_argument('--x2', help='Optional parameter 2', type=float, default=None)
parser.add_argument('--x3', help='Optional parameter 3', type=float, default=None)
parser.add_argument('--s1', help='Optional string parameter 1', type=str, default=None)

args = parser.parse_args()

match (args.pusher):
    case 'boris':
        pusher = Boris()
    case 'boris-exact':
        pusher = BorisExactRotation()
    case 'higuera-cary':
        pusher = HigueraCary()
    case 'vay':
        pusher = Vay()
    case 'chin-cator':
        pusher = ChinCatorCLF()
    case 'chin-cator-y4':
        pusher = ChinCatorYoshida4()
    case 'boris-yr4':
        pusher = BorisExactYoshida4()
    case 'boris-y4':
        pusher = BorisYoshida4()
    case 'hg-y4':
        pusher = HGYoshida4()
    case 'feili':
        pusher = FeiLiExact()
    case 'feili-lf':
        pusher = FeiLiExact(True)
    case 'gordon':
        pusher = GordonHafizi()
    case 'gordon-2nd':
        pusher = GordonHafizi(True)
    case 'zhouzhang':
        pusher = ZhouZhang()
    case 'ripperda':
        pusher = RipperdaImplicitMidpoint()
    case _:
        raise ValueError(f'Unknown pusher: {args.pusher}')

match (args.test):
    case 'gyro':
        tests.gyromotion(pusher, args.variant, args.x1, args.x2)
    case 'planewave':
        tests.planewave(pusher, args.variant, args.x1, args.x2)
    case 'exb':
        tests.ecrossb(pusher, args.variant, args.x1, args.x2)
    case 'exb-gyration':
        tests.ecrossb_gyration(pusher, args.variant, args.x1, args.x2, args.x3)
    case 'sheared':
        tests.shearedfield(pusher, args.variant, args.x1, args.x2, args.x3)
    case 'oscillating-ez':
        tests.oscillating_ez(pusher, args.variant, args.x1, args.x2, args.x3)
    case 'magnetic-bottle':
        tests.magnetic_bottle(pusher, args.variant, args.x1, args.x2, args.x3)
    case _:
        raise ValueError(f'Unknown test case: {args.test}')
