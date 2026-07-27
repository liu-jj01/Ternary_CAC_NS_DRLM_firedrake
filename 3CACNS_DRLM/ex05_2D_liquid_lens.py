"""
@author: Liu Junjie
@file: ex05_2D_liquid_lens.py
@Date: 2026/3/16 15:39
@email: liujj02999@163.com
"""
### 2,2/1  长方形  N = (200, 100) OK
###        三角形                 no OK

import time
from firedrake import *
from solver_ternaryCACNS_DRLM_Firedrake import ternaryCACNS_2D_solve_DRLM_1st as ternaryCACNS_2D_solve
from solver_ternaryCACNS_DRLM_Firedrake import ternaryCACNS_2D_solve_DRLM_2bdf as ternaryCACNS_2D_solve

from pde_ternaryCACNS import PdeternaryCACNSData05 as PdeternaryCACNSData

if __name__ == '__main__':
    # PDE parameters

    # ex05_1
    pdeParas_05_1 = {'Re': 1,
                'M': 40,  # Mobility
                'C': 10,  # constant C in SAV approach
                'S': 20,
                'epsilon': 0.018,
                'sigma12': 1,
                'sigma13': 1,
                'sigma23': 1,
                'Lambda': 7,
                'theta_eta': 1000,
                'theta_q': 100,
                }
    # ex05_2
    pdeParas_05_2 = {'Re': 1,
                'M': 40,  # Mobility
                'C': 10,  # constant C in SAV approach
                'S': 20,
                'epsilon': 0.018,
                'sigma12': 1,
                'sigma13': 0.8,
                'sigma23': 1.4,
                'Lambda': 7,
                'theta_eta': 1000,
                'theta_q': 100,
                }
    # ex05_3
    pdeParas_05_3 = {'Re': 1,
                'M': 40,  # Mobility
                'C': 10,  # constant C in SAV approach
                'S': 20,
                'epsilon': 0.018,
                'sigma12': 1,
                'sigma13': 1,
                'sigma23': 3,
                'Lambda': 7,
                'theta_eta': 1000,
                'theta_q': 100,
                }

    pdeParas_list = [pdeParas_05_1,pdeParas_05_2,pdeParas_05_3]
    pdeParas_list = [pdeParas_05_3]


    domain = {'left': 0,
              'right': 2,
              'bottom': 0,
              'top': 1,
              }
    # mesh
    N = (200, 100)

    print(f'{ternaryCACNS_2D_solve.__name__}, {PdeternaryCACNSData.__name__}')

    mesh = RectangleMesh(N[0], N[1], domain['right'], domain['top'],
                         domain['left'], domain['bottom'], quadrilateral=True)

    # Lx = domain['right'] - domain['left']
    # Ly = domain['top'] - domain['bottom']
    # mesh = PeriodicRectangleMesh(N[0], N[1], Lx, Ly, direction="x", quadrilateral=False)

    # Function spaces
    poly_order_ch = 2
    V = FunctionSpace(mesh, "CG", poly_order_ch)  # Lagrange elements
    poly_order_ns = 1
    P = FunctionSpace(mesh, "CG", poly_order_ns)
    U = VectorFunctionSpace(mesh, "CG", poly_order_ns + 1)
    NS_mix = U * P

    # Time parameters
    t0 = 0  # Initial time
    tfinal = 8  # Final time
    tsave = 0.1
    dt = 0.001

    option = {'printflag': True,
              'plotflag': False,
              'saveflag': True,
              'energyflag': True,
              'savefinal': True}

    # Record the start time
    start_time = time.time()

    # # Initialize PDE problem
    # pde = PdeternaryCACNSData(mesh, pdeParas)
    #
    # phi1, phi2, phi3, mu1, mu2, mu3, u, p, eta, q = \
    #     ternaryCACNS_2D_solve(
    #         pde, (dt, t0, tfinal, tsave),
    #         V, P, U, NS_mix,
    #         option
    #     )

    for i, pdeParas in enumerate(pdeParas_list, start=1):
        print(
            f"Running case {i}: sigma12={pdeParas['sigma12']}, sigma13={pdeParas['sigma13']}, sigma23={pdeParas['sigma23']}")

        pde = PdeternaryCACNSData(mesh, pdeParas)

        phi1, phi2, phi3, mu1, mu2, mu3, u, p, eta, q = \
            ternaryCACNS_2D_solve(
                pde, (dt, t0, tfinal, tsave),
                V, P, U, NS_mix,
                option
            )

