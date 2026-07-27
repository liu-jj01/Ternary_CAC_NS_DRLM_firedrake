"""
@author: Liu Junjie
@file: ex01_time_accuracy_ternaryCACNS_2D.py
@Date: 2026/3/5 14:18
@email: liujj02999@163.com
"""


from scipy import io
import os
import numpy as np
from firedrake import *
import matplotlib.pyplot as plt
import time

from solver_ternaryCACNS_DRLM_Firedrake import ternaryCACNS_2D_solve_DRLM_1st as ternaryCACNS_2D_solve
# from solver_ternaryCACNS_DRLM_Firedrake import ternaryCACNS_2D_solve_DRLM_2bdf as ternaryCACNS_2D_solve

from pde_ternaryCACNS import PdeternaryCACNSData01 as PdeternaryCACNSData


def compute_order(dt_array, error_list):
    """Calculate convergence rates from errors and time steps (order = log(error ratio)/log(dt ratio))."""
    order = np.zeros_like(error_list)
    log_dt = np.log(dt_array[:-1] / dt_array[1:])
    order[1:] = np.log(error_list[:-1] / error_list[1:]) / log_dt
    return order


if __name__ == '__main__':
    # PDE parameters
    pdeParas = {'Re': 1,
                'M': 50,  # Mobility
                'C': 10,  # constant C in SAV approach
                'S': 20,
                'epsilon': 0.018,
                'sigma12': 1,
                'sigma13': 1,
                'sigma23': 1,
                'Lambda': 7,
                'theta_eta': 200,  # 100,500 no good
                'theta_q': 100
                }

    domain = {'left': 0,
              'right': 2,
              'bottom': 0,
              'top': 1,
              }

    # Mesh resolution
    N = (128, 64)
    # N = (200, 100)
    # N = (256, 128)

    print(f'{ternaryCACNS_2D_solve.__name__}, {PdeternaryCACNSData.__name__}')

    # Create mesh
    mesh = RectangleMesh(N[0], N[1], domain['right'], domain['top'],
                         domain['left'], domain['bottom'], quadrilateral=True)

    # mesh = PeriodicRectangleMesh(N[0], N[1], domain['right'], domain['top'],
    #                              direction="both", quadrilateral=False)

    # Initialize PDE problem
    pde = PdeternaryCACNSData(mesh, pdeParas)

    # Function spaces
    poly_order_ch = 2
    # poly_order_ch = 1
    V = FunctionSpace(mesh, "CG", poly_order_ch)  # Lagrange elements
    poly_order_ns = 2
    poly_order_ns = 1
    P = FunctionSpace(mesh, "CG", poly_order_ns)
    U = VectorFunctionSpace(mesh, "CG", poly_order_ns + 1)
    NS_mix = U * P

    # Time parameters
    t0 = 0  # Initial time
    tfinal = 0.01  # Final time
    tsave = 1.0 * (tfinal - t0)  # Time for intermediate save
    dt_array = 1e-2 * np.array([(1 / 2) ** k for k in range(4, 9)])  # Time step array
    dt_array = 1e-2 * np.array([(1 / 2) ** k for k in range(4, 10)])  # Time step array
    # dt_array = 1e-2 * np.array([(1 / 2) ** k for k in range(6, 11)])  # Time step array

    # Reference time step
    dt_ref = dt_array[-1] / 5

    # dt_array = 1e-2 * np.array([(1 / 2) ** k for k in range(4, 6)])  # Time step array
    # dt_ref = dt_array[-1] / 5 / 2**3

    print(f'dt_array = {dt_array}, dt_ref = {dt_ref}, t0 = {t0}, tfinal = {tfinal}')
    print(f'N = {N}, Domain=[left:{domain["left"]}, right:{domain["right"]}, bottom:{domain["bottom"]}, top:{domain["top"]}]')
    print(f'poly_order_ch = {poly_order_ch}, poly_order_ns = {poly_order_ns}')

    # option
    option = {'printflag': True,
              'plotflag': False,
              'saveflag': False,
              'energyflag': False,
              'savefinal': False}

    # Record the start time
    start_time = time.time()

    # Run reference solution if needed
    if dt_ref is not None and not hasattr(pde, 'compute_rhs'):
        print('Compute reference solution')
        P_time = (dt_ref, t0, tfinal, tsave)
        phi_1_ref, phi_2_ref, phi_3_ref, mu_1_ref, mu_2_ref, mu_3_ref, u_ref, p_ref, eta_ref, q_ref \
            = ternaryCACNS_2D_solve(pde, P_time, V, P, U, NS_mix, option)
        phi_1_exact, phi_2_exact, phi_3_exact = phi_1_ref, phi_2_ref, phi_3_ref
        mu_1_exact, mu_2_exact, mu_3_exact = mu_1_ref, mu_2_ref, mu_3_ref
        u_exact, p_exact = u_ref, p_ref
        eta_exact, q_exact = eta_ref, q_ref
    else:  # Compute exact solution at final time
        print('Compute exact solution')
        pde.t.assign(tfinal)
        phi_1_exact, phi_2_exact, phi_3_exact = pde.phi_1_exact, pde.phi_2_exact, pde.phi_3_exact
        mu_1_exact, mu_2_exact, mu_3_exact = pde.mu_1_exact, pde.mu_2_exact, pde.mu_3_exact
        u_exact, p_exact = pde.u_exact, pde.p_exact
        eta_exact = 1.0
        q_exact = 1.0

    # Initialize error arrays
    errorl2phi_1 = []  # L2 error for phi (exact)
    errorl2phi_2 = []  # L2 error for phi (exact)
    errorl2phi_3 = []  # L2 error for phi (exact)
    errorl2phi = []  # NEW: L2 error for the combined phi error

    errorl2u = []  # L2 error for u (exact)
    errorl2p = []  # L2 error for p (exact)

    errorl2eta = []  # L2 error for eta (exact)
    errorl2q = []  # L2 error for q (exact)

    # Run simulations and compute errors
    for dt in dt_array:
        P_time = (dt, t0, tfinal, tsave)
        phi_1, phi_2, phi_3, mu_1, mu_2, mu_3, u_next, p_next, eta_next, q_next \
            = ternaryCACNS_2D_solve(pde, P_time, V, P, U, NS_mix, option)
        # Compute errors against exact solution
        errorl2phi_1.append(errornorm(phi_1_exact, phi_1, 'L2'))
        errorl2phi_2.append(errornorm(phi_2_exact, phi_2, 'L2'))
        errorl2phi_3.append(errornorm(phi_3_exact, phi_3, 'L2'))

        e_combined = np.sqrt(errornorm(phi_1_exact, phi_1, 'L2') ** 2
                            + errornorm(phi_2_exact, phi_2, 'L2') ** 2
                            + errornorm(phi_3_exact, phi_3, 'L2') ** 2)
        errorl2phi.append(e_combined)

        errorl2u.append(errornorm(u_exact, u_next, 'L2'))
        errorl2p.append(errornorm(p_exact, p_next, 'L2'))

        eta_next_val = float(eta_next)
        eta_exact_val = float(eta_exact)

        q_next_val = float(q_next)
        q_exact_val = float(q_exact)

        error_eta = abs(eta_next_val - eta_exact_val)
        error_q = abs(q_next_val - q_exact_val)

        # 3. 将计算得到的纯数字添加到列表中
        errorl2eta.append(error_eta)
        errorl2q.append(error_q)

    # Record the end time
    end_time = time.time()

    # Calculate the running time
    total_time = end_time - start_time
    print(f"Program running time: {total_time} seconds")

    # Save error data to .mat file
    mdic = {'dt': dt_array,
            'errorl2phi_1': errorl2phi_1,
            'errorl2phi_2': errorl2phi_2,
            'errorl2phi_3': errorl2phi_3,
            'errorl2phi': errorl2phi,
            'errorl2u': errorl2u,
            'errorl2p': errorl2p,
            'errorl2eta': errorl2eta,
            'errorl2q': errorl2q
            }

    os.makedirs(pde.name, exist_ok=True)
    io.savemat(f'{pde.name}/ErrorData_{ternaryCACNS_2D_solve.__name__}_CH_{poly_order_ch}_NS_{poly_order_ns}.mat', mdic)

    # Load error data from .mat file
    ErrorData = io.loadmat(
        f'{pde.name}/ErrorData_{ternaryCACNS_2D_solve.__name__}_CH_{poly_order_ch}_NS_{poly_order_ns}.mat',
        squeeze_me=True)
    dt_array = ErrorData['dt']
    errorl2phi_1 = ErrorData['errorl2phi_1']
    errorl2phi_2 = ErrorData['errorl2phi_2']
    errorl2phi_3 = ErrorData['errorl2phi_3']
    errorl2phi = ErrorData['errorl2phi']
    errorl2u = ErrorData['errorl2u']
    errorl2p = ErrorData['errorl2p']

    errorl2eta = ErrorData['errorl2eta']
    errorl2q = ErrorData['errorl2q']

    # Organize error data in dictionary
    error_data = {
        'phi_1_l2': errorl2phi_1,
        'phi_2_l2': errorl2phi_2,
        'phi_3_l2': errorl2phi_3,
        'phi_l2': errorl2phi,
        'u_l2': errorl2u,
        'p_l2': errorl2p,
        'eta_l2': errorl2eta,
        'q_l2': errorl2q
    }

    # print(error_data)

    # Compute convergence rates
    orders = {
        'phi_1_l2': compute_order(dt_array, error_data['phi_1_l2']),
        'phi_2_l2': compute_order(dt_array, error_data['phi_2_l2']),
        'phi_3_l2': compute_order(dt_array, error_data['phi_3_l2']),
        'phi_l2': compute_order(dt_array, error_data['phi_l2']),
        'u_l2': compute_order(dt_array, error_data['u_l2']),
        'p_l2': compute_order(dt_array, error_data['p_l2']),
        'eta_l2': compute_order(dt_array, error_data['eta_l2']),
        'q_l2': compute_order(dt_array, error_data['q_l2'])
    }

# Define table headers
headers = [
    ("dt", 10),
    ("error phi_1 (L2)", 16), ("Rate", 8),
    ("error phi_2 (L2)", 16), ("Rate", 8),
    ("error phi_3 (L2)", 16), ("Rate", 8),
    ("error phi (L2)", 16), ("Rate", 8),
    ("error u (l2)", 16), ("Rate", 8),
    ("error p (l2)", 16), ("Rate", 8),
    ("error eta (l2)", 16), ("Rate", 8),
    ("error q (l2)", 16), ("Rate", 8),
]

# Print table header
header_fmt = "".join([f"{{{i}:<{width}}}" for i, (_, width) in enumerate(headers)])
print(header_fmt.format(*[title for title, width in headers]))

# Print data rows
for i in range(len(dt_array)):
    row_data = [
        dt_array[i],  # dt
        # Exact solution errors
        error_data['phi_1_l2'][i], orders['phi_1_l2'][i],
        error_data['phi_2_l2'][i], orders['phi_2_l2'][i],
        error_data['phi_3_l2'][i], orders['phi_3_l2'][i],
        error_data['phi_l2'][i], orders['phi_l2'][i],
        error_data['u_l2'][i], orders['u_l2'][i],
        error_data['p_l2'][i], orders['p_l2'][i],
        error_data['eta_l2'][i], orders['eta_l2'][i],
        error_data['q_l2'][i], orders['q_l2'][i],
    ]

    # Format string for data rows
    fmt_str = (
            "{:<10.6f}  " +
            "{:<11.4e}   {:<10.2f}" * 8
    ).rstrip()

    print(fmt_str.format(*row_data))

"""
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 200, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    3.7162e-03    0.00      3.7162e-03    0.00      5.4190e-03    0.00      7.5489e-03    0.00      4.5104e-04    0.00      2.7119e-02    0.00      7.4185e-08    0.00      4.0893e-09    0.00      
0.000313    1.9620e-03    0.92      1.9620e-03    0.92      2.8933e-03    0.91      4.0088e-03    0.91      2.7078e-04    0.74      1.5070e-02    0.85      4.4062e-08    0.75      2.3516e-09    0.80      
0.000156    9.9381e-04    0.98      9.9381e-04    0.98      1.4777e-03    0.97      2.0394e-03    0.98      1.4780e-04    0.87      7.8348e-03    0.94      2.3773e-08    0.89      1.2455e-09    0.92      
0.000078    4.8123e-04    1.05      4.8123e-04    1.05      7.1924e-04    1.04      9.9018e-04    1.04      7.4471e-05    0.99      3.8412e-03    1.03      1.1887e-08    1.00      6.1565e-10    1.02      
0.000039    2.1644e-04    1.15      2.1644e-04    1.15      3.2443e-04    1.15      4.4604e-04    1.15      3.4184e-05    1.12      1.7379e-03    1.14      5.4327e-09    1.13      2.7893e-10    1.14      
"""


"""    
theta_eta = 80
theta_q = 144
ternaryCACNS_2D_solve_DRLM_2bdf, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 100}
dt_array = [6.25000e-04 3.12500e-04 1.56250e-04 7.81250e-05 3.90625e-05], dt_ref = 7.8125e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      9.5857e-10    1.85      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      2.4653e-10    1.96      2.6485e-12    1.95      

"""

"""
ternaryCACNS_2D_solve_DRLM_2bdf, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 300}
dt_array = [0.000625   0.0003125  0.00015625], dt_ref = 7.8125e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      5.5097e-11    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      6.8726e-12    3.00      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      1.5352e-11    -1.16     

{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 80}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      2.0661e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      2.5787e-11    3.00      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      5.7581e-11    -1.16     

{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 50}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      3.3058e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      4.1249e-11    3.00      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      9.2122e-11    -1.16     

"""

"""
      1      eta       q       2    eta      q          
  1          80       144           80      50            
  2          80       144           80      30           
  3          80       144           80      100            
"""

"""
result
1
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 50}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      1.6451e-09    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      6.7546e-10    1.28      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      2.7631e-10    1.29      

2
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 30}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      3.2077e-09    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      1.3798e-09    1.22      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      5.9102e-10    1.22      

3
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 80, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3157e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1328e-08    1.55      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.4515e-09    1.71      4.0174e-11    1.87      


"""

"""
theta_eta = 80
theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 200, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      4.1513e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4323e-04    1.96      1.4463e-08    1.52      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      4.3863e-09    1.72      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      1.2099e-09    1.86      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      3.0979e-10    1.97      2.6485e-12    1.95      


theta_eta = 100
theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 200, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.2096e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1152e-08    1.53      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.3844e-09    1.72      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      9.3439e-10    1.86      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      2.3940e-10    1.96      2.6485e-12    1.95      

    theta_eta = 100
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 300, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3953e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1849e-08    1.52      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.5921e-09    1.72      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      9.9020e-10    1.86      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      2.5344e-10    1.97      2.6485e-12    1.95      

{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 500, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.5439e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.2406e-08    1.51      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.7583e-09    1.72      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      1.0348e-09    1.86      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      2.6466e-10    1.97      2.6485e-12    1.95      

    theta_eta = 500
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 500, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      5.3052e-09    0.00      4.7294e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.8125e-09    1.55      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      5.5227e-10    1.71      4.0175e-11    1.87      

{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 10000, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      7.4220e-09    0.00      4.7294e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      2.6066e-09    1.51      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      7.8902e-10    1.72      4.0175e-11    1.87      

    theta_eta = 1000
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 10000, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.6553e-09    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.2824e-09    1.51      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.8827e-10    1.72      4.0175e-11    1.87      

'theta_eta': 100, 'theta_q': 100       no good
"""

"""
    theta_eta = 1000
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 300, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      5.2966e-11    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      6.8963e-11    -0.38     1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      1.4711e-11    2.23      4.0174e-11    1.87      

    theta_eta = 100
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 300, 'theta_q': 100}
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      3.3953e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      1.1849e-08    1.52      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      3.5921e-09    1.72      4.0174e-11    1.87      

Process finished with exit code 0


"""

"""
    theta_eta = 100
    theta_q = 144
/home/ljj2002/firedrake/venv-firedrake/bin/python3.10 /mnt/f/wsl_in_project/firedrake_code/33_TernaryCACNS/3CACNS_DRLM/ex01_time_accuracy_ternaryCACNS_2D.py 
firedrake:WARNING OMP_NUM_THREADS is not set or is set to a value greater than 1, we suggest setting OMP_NUM_THREADS=1 to improve performance
ternaryCACNS_2D_solve_DRLM_2bdf, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 100, 'theta_q': 100}
dt_array = [6.25000e-04 3.12500e-04 1.56250e-04 7.81250e-05 3.90625e-05], dt_ref = 7.8125e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
Compute reference solution
t=0.0100/0.010, dt=7.8125e-06, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=6.2500e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.1250e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.5625e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=7.8125e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.9063e-05, eta=1.000000, q=1.000000
Program running time: 1412.732792377472 seconds
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2073e-04    0.00      4.2073e-04    0.00      6.8874e-04    0.00      9.1015e-04    0.00      8.4600e-05    0.00      2.5070e-03    0.00      2.6526e-08    0.00      4.7293e-10    0.00      
0.000313    1.0879e-04    1.95      1.0879e-04    1.95      1.8014e-04    1.93      2.3690e-04    1.94      2.3322e-05    1.86      6.4322e-04    1.96      9.0625e-09    1.55      1.4712e-10    1.68      
0.000156    2.7988e-05    1.96      2.7988e-05    1.96      4.6463e-05    1.95      6.1037e-05    1.96      6.1692e-06    1.92      1.6668e-04    1.95      2.7612e-09    1.71      4.0174e-11    1.87      
0.000078    7.0727e-06    1.98      7.0727e-06    1.98      1.1746e-05    1.98      1.5428e-05    1.98      1.5820e-06    1.96      4.2414e-05    1.97      7.6682e-10    1.85      1.0268e-11    1.97      
0.000039    1.7317e-06    2.03      1.7317e-06    2.03      2.8758e-06    2.03      3.7773e-06    2.03      3.9052e-07    2.02      1.0432e-05    2.02      1.9720e-10    1.96      2.6485e-12    1.95      

/home/ljj2002/firedrake/venv-firedrake/bin/python3.10 /mnt/f/wsl_in_project/firedrake_code/33_TernaryCACNS/3CACNS_DRLM/ex01_time_accuracy_ternaryCACNS_2D.py 
firedrake:WARNING OMP_NUM_THREADS is not set or is set to a value greater than 1, we suggest setting OMP_NUM_THREADS=1 to improve performance
ternaryCACNS_2D_solve_DRLM_1st, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 100, 'theta_q': 100}
dt_array = [6.25000e-04 3.12500e-04 1.56250e-04 7.81250e-05 3.90625e-05], dt_ref = 7.8125e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
Compute reference solution
t=0.0100/0.010, dt=7.8125e-06, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=6.2500e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.1250e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.5625e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=7.8125e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.9063e-05, eta=1.000000, q=1.000000
Program running time: 1564.883128643036 seconds
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    3.7162e-03    0.00      3.7162e-03    0.00      5.4190e-03    0.00      7.5489e-03    0.00      4.5104e-04    0.00      2.7119e-02    0.00      1.4837e-07    0.00      4.0893e-09    0.00      
0.000313    1.9620e-03    0.92      1.9620e-03    0.92      2.8933e-03    0.91      4.0088e-03    0.91      2.7078e-04    0.74      1.5070e-02    0.85      8.8123e-08    0.75      2.3516e-09    0.80      
0.000156    9.9381e-04    0.98      9.9381e-04    0.98      1.4777e-03    0.97      2.0394e-03    0.98      1.4780e-04    0.87      7.8348e-03    0.94      4.7546e-08    0.89      1.2455e-09    0.92      
0.000078    4.8123e-04    1.05      4.8123e-04    1.05      7.1924e-04    1.04      9.9018e-04    1.04      7.4471e-05    0.99      3.8412e-03    1.03      2.3774e-08    1.00      6.1565e-10    1.02      
0.000039    2.1644e-04    1.15      2.1644e-04    1.15      3.2443e-04    1.15      4.4604e-04    1.15      3.4184e-05    1.12      1.7379e-03    1.14      1.0865e-08    1.13      2.7893e-10    1.14      


"""

"""
/home/ljj2002/firedrake/venv-firedrake/bin/python3.10 /mnt/f/wsl_in_project/firedrake_code/33_TernaryCACNS/3CACNS_DRLM/ex01_time_accuracy_ternaryCACNS_2D.py 
firedrake:WARNING OMP_NUM_THREADS is not set or is set to a value greater than 1, we suggest setting OMP_NUM_THREADS=1 to improve performance
ternaryCACNS_2D_solve_DRLM_1st, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 50, 'theta_q': 100}
dt_array = [6.250000e-04 3.125000e-04 1.562500e-04 7.812500e-05 3.906250e-05
 1.953125e-05], dt_ref = 3.90625e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
Compute reference solution
t=0.0100/0.010, dt=3.9063e-06, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=6.2500e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.1250e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.5625e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=7.8125e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.9063e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.9531e-05, eta=1.000000, q=1.000000
Program running time: 2770.4501950740814 seconds
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    3.7427e-03    0.00      3.7427e-03    0.00      5.4587e-03    0.00      7.6035e-03    0.00      4.5542e-04    0.00      2.7335e-02    0.00      2.9952e-07    0.00      4.1244e-09    0.00      
0.000313    1.9891e-03    0.91      1.9891e-03    0.91      2.9340e-03    0.90      4.0646e-03    0.90      2.7517e-04    0.73      1.5289e-02    0.84      1.7903e-07    0.74      2.3867e-09    0.79      
0.000156    1.0211e-03    0.96      1.0211e-03    0.96      1.5187e-03    0.95      2.0957e-03    0.96      1.5220e-04    0.85      8.0552e-03    0.92      9.7879e-08    0.87      1.2806e-09    0.90      
0.000078    5.0857e-04    1.01      5.0857e-04    1.01      7.6034e-04    1.00      1.0466e-03    1.00      7.8873e-05    0.95      4.0620e-03    0.99      5.0335e-08    0.96      6.5076e-10    0.98      
0.000039    2.4380e-04    1.06      2.4380e-04    1.06      3.6556e-04    1.06      5.0251e-04    1.06      3.8587e-05    1.03      1.9588e-03    1.05      2.4518e-08    1.04      3.1404e-10    1.05      
0.000020    1.0904e-04    1.16      1.0904e-04    1.16      1.6374e-04    1.16      2.2492e-04    1.16      1.7436e-05    1.15      8.7853e-04    1.16      1.1052e-08    1.15      1.4043e-10    1.16      

"""

"""
/home/ljj2002/firedrake/venv-firedrake/bin/python3.10 /mnt/f/wsl_in_project/firedrake_code/33_TernaryCACNS/3CACNS_DRLM/ex01_time_accuracy_ternaryCACNS_2D.py 
firedrake:WARNING OMP_NUM_THREADS is not set or is set to a value greater than 1, we suggest setting OMP_NUM_THREADS=1 to improve performance
ternaryCACNS_2D_solve_DRLM_2bdf, PdeternaryCACNSData01
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 50, 'theta_q': 100}
dt_array = [6.250000e-04 3.125000e-04 1.562500e-04 7.812500e-05 3.906250e-05
 1.953125e-05], dt_ref = 3.90625e-06, t0 = 0, tfinal = 0.01
N = (64, 32), Domain=[left:0, right:2, bottom:0, top:1]
poly_order_ch = 2, poly_order_ns = 2
Compute reference solution
t=0.0100/0.010, dt=3.9063e-06, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=6.2500e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.1250e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.5625e-04, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=7.8125e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=3.9063e-05, eta=1.000000, q=1.000000
t=0.0100/0.010, dt=1.9531e-05, eta=1.000000, q=1.000000
Program running time: 3064.006727695465 seconds
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate    
0.000625    4.2078e-04    0.00      4.2078e-04    0.00      6.8883e-04    0.00      9.1027e-04    0.00      8.4612e-05    0.00      2.5073e-03    0.00      1.5388e-08    0.00      4.7297e-10    0.00      
0.000313    1.0885e-04    1.95      1.0885e-04    1.95      1.8023e-04    1.93      2.3702e-04    1.94      2.3334e-05    1.86      6.4355e-04    1.96      4.8868e-09    1.65      1.4716e-10    1.68      
0.000156    2.8043e-05    1.96      2.8043e-05    1.96      4.6554e-05    1.95      6.1156e-05    1.95      6.1816e-06    1.92      1.6701e-04    1.95      1.5187e-09    1.69      4.0209e-11    1.87      
0.000078    7.1273e-06    1.98      7.1273e-06    1.98      1.1837e-05    1.98      1.5547e-05    1.98      1.5944e-06    1.95      4.2744e-05    1.97      4.3564e-10    1.80      1.0306e-11    1.96      
0.000039    1.7863e-06    2.00      1.7863e-06    2.00      2.9665e-06    2.00      3.8963e-06    2.00      4.0294e-07    1.98      1.0763e-05    1.99      1.1671e-10    1.90      2.6861e-12    1.94      
0.000020    4.3534e-07    2.04      4.3534e-07    2.04      7.2290e-07    2.04      9.4954e-07    2.04      9.8699e-08    2.03      2.6309e-06    2.03      2.9389e-11    1.99      7.4185e-13    1.86      


"""

"""
    theta_eta = 400
    theta_q = 144
dt         error eta (l2)  Rate    error q (l2)    Rate    
0.000625    3.5201e-09    0.00      3.2788e-10    0.00      
0.000313    1.1078e-09    1.67      9.4468e-11    1.80      
0.000156    3.3176e-10    1.74      2.4844e-11    1.93      
0.000078    9.2165e-11    1.85      6.2357e-12    1.99      
0.000039    2.3750e-11    1.96      1.6258e-12    1.94      

    theta_eta = 450
    theta_q = 144
dt          error eta (l2)  Rate    error q (l2)    Rate    
0.000625     2.7777e-09    0.00      3.2788e-10    0.00      
0.000313     8.4814e-10    1.71      9.4468e-11    1.80      
0.000156     2.5350e-10    1.74      2.4844e-11    1.93      
0.000078     7.0707e-11    1.84      6.2357e-12    1.99      
0.000039     1.8267e-11    1.95      1.6258e-12    1.94      

    theta_eta = 500
    theta_q = 144
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 200, 'theta_q': 100}
dt           error eta (l2)  Rate    error q (l2)    Rate    
0.000625      2.1842e-09    0.00      3.2791e-10    0.00      
0.000313      6.4088e-10    1.77      9.4497e-11    1.79      
0.000156      1.9136e-10    1.74      2.4873e-11    1.93      
0.000078      5.4009e-11    1.82      6.2648e-12    1.99      
0.000039      1.4346e-11    1.91      1.6549e-12    1.92      
0.000020      3.5680e-12    2.01      4.5919e-13    1.85      


    theta_eta = 550
    theta_q = 144
dt           error eta (l2)  Rate    error q (l2)    Rate    
0.000625      1.6977e-09    0.00      3.2788e-10    0.00      
0.000313      4.7045e-10    1.85      9.4468e-11    1.80      
0.000156      1.3967e-10    1.75      2.4844e-11    1.93      
0.000078      3.9509e-11    1.82      6.2357e-12    1.99      
0.000039      1.0308e-11    1.94      1.6258e-12    1.94      

    theta_eta = 530
    theta_q = 144
dt           error eta (l2)  Rate    error q (l2)    Rate    
0.000625      1.8811e-09    0.00      3.2788e-10    0.00      
0.000313      5.3459e-10    1.82      9.4468e-11    1.80      
0.000156      1.5899e-10    1.75      2.4844e-11    1.93      
0.000078      4.4805e-11    1.83      6.2357e-12    1.99      
0.000039      1.1662e-11    1.94      1.6258e-12    1.94      
 
    theta_eta = 600
    theta_q = 144
dt         error eta (l2)  Rate    error q (l2)    Rate    
0.000625    1.2928e-09    0.00      3.2788e-10    0.00      
0.000313    3.2882e-10    1.98      9.4468e-11    1.80      
0.000156    9.6977e-11    1.76      2.4844e-11    1.93      
0.000078    2.7807e-11    1.80      6.2357e-12    1.99      
0.000039    7.3370e-12    1.92      1.6258e-12    1.94      

    theta_eta = 620
    theta_q = 144
dt          error eta (l2)  Rate    error q (l2)    Rate    
0.000625     1.1491e-09    0.00      3.2788e-10    0.00    
0.000313     2.7857e-10    2.04      9.4468e-11    1.80
0.000156     8.1837e-11    1.77      2.4844e-11    1.93
0.000078     2.3656e-11    1.79      6.2357e-12    1.99      
0.000039     6.2835e-12    1.91      1.6258e-12    1.94      
   
    theta_eta = 650
    theta_q = 144
dt          error eta (l2)  Rate    error q (l2)    Rate    
0.000625     9.5011e-10    0.00      3.2788e-10    0.00      
0.000313     2.0898e-10    2.18      9.4468e-11    1.80      
0.000156     6.0864e-11    1.78      2.4844e-11    1.93      
0.000078     1.7907e-11    1.77      6.2357e-12    1.99      
0.000039     4.8260e-12    1.89      1.6258e-12    1.94      


    theta_eta = 700
    theta_q = 144
 error eta (l2)  Rate    error q (l2)    Rate    
 6.5639e-10    0.00      3.2788e-10    0.00      
 1.0626e-10    2.63      9.4467e-11    1.80      
 2.9904e-11    1.83      2.4844e-11    1.93      
 9.4176e-12    1.67      6.2357e-12    1.99      
 2.6398e-12    1.83      1.6258e-12    1.94      

    theta_eta = 800
    theta_q = 144
dt         error eta (l2)  Rate    error q (l2)    Rate    
0.000625    1.7913e-10    0.00      3.2788e-10    0.00      
0.000313    6.0645e-11    1.56      9.4467e-11    1.80      
0.000156    2.0379e-11    1.57      2.4844e-11    1.93      
0.000078    4.3565e-12    2.23      6.2357e-12    1.99      
0.000039    8.5310e-13    2.35      1.6258e-12    1.94      

"""

"""
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate
0.000625    2.9532e-03    0.00      2.9532e-03    0.00      4.2212e-03    0.00      5.9381e-03    0.00      6.9438e-05    0.00      1.9212e-02    0.00      2.8188e-08    0.00      2.9648e-10    0.00
0.000313    1.4347e-03    1.04      1.4347e-03    1.04      2.0584e-03    1.04      2.8903e-03    1.04      3.2380e-05    1.10      1.0142e-02    0.92      1.6838e-08    0.74      1.8151e-10    0.71
0.000156    7.0121e-04    1.03      7.0121e-04    1.03      1.0097e-03    1.03      1.4153e-03    1.03      1.5746e-05    1.04      5.1334e-03    0.98      9.1961e-09    0.87      9.7487e-11    0.90
0.000078    3.4096e-04    1.04      3.4096e-04    1.04      4.9229e-04    1.04      6.8911e-04    1.04      7.8175e-06    1.01      2.5293e-03    1.02      4.7263e-09    0.96      4.9169e-11    0.99
0.000039    1.6158e-04    1.08      1.6158e-04    1.08      2.3368e-04    1.08      3.2684e-04    1.08      3.7804e-06    1.05      1.2047e-03    1.07      2.3015e-09    1.04      2.3613e-11    1.06
0.000020    7.1865e-05    1.17      7.1865e-05    1.17      1.0402e-04    1.17      1.4543e-04    1.17      1.7034e-06    1.15      5.3687e-04    1.17      1.0373e-09    1.15      1.0523e-11    1.17

dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    2.8010e-04    0.00      2.8010e-04    0.00      4.1936e-04    0.00      5.7686e-04    0.00      9.8970e-06    0.00      1.3187e-03    0.00      1.9976e-09    0.00      6.2715e-11    0.00   
0.000313    6.8306e-05    2.04      6.8306e-05    2.04      1.0350e-04    2.02      1.4157e-04    2.03      2.1151e-06    2.23      2.8516e-04    2.21      7.5431e-10    1.41      1.5939e-11    1.98   
0.000156    1.7130e-05    2.00      1.7130e-05    2.00      2.6064e-05    1.99      3.5584e-05    1.99      4.8769e-07    2.12      6.7910e-05    2.07      1.9993e-10    1.92      4.0354e-12    1.98   
0.000078    4.2959e-06    2.00      4.2960e-06    2.00      6.5477e-06    1.99      8.9321e-06    1.99      1.1689e-07    2.06      1.6637e-05    2.03      4.8316e-11    2.05      1.0016e-12    2.01   
0.000039    1.0694e-06    2.01      1.0694e-06    2.01      1.6313e-06    2.00      2.2245e-06    2.01      2.8420e-08    2.04      4.0961e-06    2.02      1.1523e-11    2.07      2.4070e-13    2.06   
0.000020    2.5970e-07    2.04      2.5974e-07    2.04      3.9638e-07    2.04      5.4040e-07    2.04      6.8187e-09    2.06      9.8954e-07    2.05      2.7378e-12    2.07      3.9968e-15    5.91   

dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    2.9355e-03    0.00      2.9355e-03    0.00      4.1963e-03    0.00      5.9028e-03    0.00      7.3419e-05    0.00      1.7411e-02    0.00      6.9808e-08    0.00      1.9313e-09    0.00   
0.000313    1.4167e-03    1.05      1.4167e-03    1.05      2.0328e-03    1.05      2.8542e-03    1.05      3.4117e-05    1.11      9.2824e-03    0.91      4.1436e-08    0.75      1.1646e-09    0.73   
0.000156    6.8317e-04    1.05      6.8317e-04    1.05      9.8387e-04    1.05      1.3789e-03    1.05      1.6292e-05    1.07      4.6769e-03    0.99      2.2333e-08    0.89      6.2410e-10    0.90   
0.000078    3.2294e-04    1.08      3.2294e-04    1.08      4.6632e-04    1.08      6.5271e-04    1.08      7.8114e-06    1.06      2.2500e-03    1.06      1.1160e-08    1.00      3.0797e-10    1.02   
0.000039    1.4358e-04    1.17      1.4358e-04    1.17      2.0766e-04    1.17      2.9044e-04    1.17      3.5278e-06    1.15      1.0075e-03    1.16      5.0990e-09    1.13      1.3856e-10    1.15   


dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    2.8018e-04    0.00      2.8018e-04    0.00      4.1945e-04    0.00      5.7701e-04    0.00      1.0093e-05    0.00      1.1134e-03    0.00      1.9983e-09    0.00      6.5810e-10    0.00   
0.000313    6.8301e-05    2.04      6.8301e-05    2.04      1.0347e-04    2.02      1.4155e-04    2.03      2.1561e-06    2.23      2.3870e-04    2.22      7.5439e-10    1.41      2.0096e-10    1.71   
0.000156    1.7104e-05    2.00      1.7104e-05    2.00      2.6019e-05    1.99      3.5526e-05    1.99      4.9662e-07    2.12      5.6703e-05    2.07      1.9973e-10    1.92      5.5745e-11    1.85   
0.000078    4.2651e-06    2.00      4.2652e-06    2.00      6.4985e-06    2.00      8.8664e-06    2.00      1.1842e-07    2.07      1.3812e-05    2.04      4.8023e-11    2.06      1.4596e-11    1.93   
0.000039    1.0373e-06    2.04      1.0373e-06    2.04      1.5815e-06    2.04      2.1571e-06    2.04      2.8155e-08    2.07      3.3225e-06    2.06      1.1206e-11    2.10      3.7914e-12    1.94   

dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    2.9526e-03    0.00      2.9526e-03    0.00      4.2210e-03    0.00      5.9374e-03    0.00      7.3734e-05    0.00      1.7532e-02    0.00      7.0462e-08    0.00      1.9484e-09    0.00   
0.000313    1.4344e-03    1.04      1.4344e-03    1.04      2.0583e-03    1.04      2.8899e-03    1.04      3.4504e-05    1.10      9.4075e-03    0.90      4.2089e-08    0.74      1.1817e-09    0.72   
0.000156    7.0104e-04    1.03      7.0104e-04    1.03      1.0097e-03    1.03      1.4151e-03    1.03      1.6721e-05    1.05      4.8033e-03    0.97      2.2987e-08    0.87      6.4119e-10    0.88   
0.000078    3.4089e-04    1.04      3.4089e-04    1.04      4.9232e-04    1.04      6.8905e-04    1.04      8.2565e-06    1.02      2.3766e-03    1.02      1.1814e-08    0.96      3.2506e-10    0.98   
0.000039    1.6155e-04    1.08      1.6155e-04    1.08      2.3369e-04    1.07      3.2682e-04    1.08      3.9772e-06    1.05      1.1343e-03    1.07      5.7528e-09    1.04      1.5565e-10    1.06   
0.000020    7.1850e-05    1.17      7.1850e-05    1.17      1.0403e-04    1.17      1.4542e-04    1.17      1.7880e-06    1.15      5.0600e-04    1.16      2.5930e-09    1.15      6.8964e-11    1.17   

dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    2.8021e-04    0.00      2.8021e-04    0.00      4.1949e-04    0.00      5.7707e-04    0.00      1.0094e-05    0.00      1.1135e-03    0.00      1.9986e-09    0.00      6.5815e-10    0.00   

0.000313    6.8334e-05    2.04      6.8334e-05    2.04      1.0352e-04    2.02      1.4162e-04    2.03      2.1569e-06    2.23      2.3880e-04    2.22      7.5471e-10    1.41      2.0102e-10    1.71   

0.000156    1.7137e-05    2.00      1.7137e-05    2.00      2.6069e-05    1.99      3.5594e-05    1.99      4.9749e-07    2.12      5.6806e-05    2.07      2.0005e-10    1.92      5.5799e-11    1.85   

0.000078    4.2976e-06    2.00      4.2977e-06    2.00      6.5481e-06    1.99      8.9340e-06    1.99      1.1929e-07    2.06      1.3915e-05    2.03      4.8346e-11    2.05      1.4651e-11    1.93   

0.000039    1.0698e-06    2.01      1.0699e-06    2.01      1.6311e-06    2.01      2.2248e-06    2.01      2.9021e-08    2.04      3.4255e-06    2.02      1.1529e-11    2.07      3.8460e-12    1.93   

0.000020    2.5981e-07    2.04      2.5985e-07    2.04      3.9630e-07    2.04      5.4044e-07    2.04      6.9679e-09    2.06      8.2713e-07    2.05      2.7371e-12    2.07      1.0070e-12    1.93   


"""

"""
{'epsilon': 0.018, 'Re': 1, 'M': 40, 'C': 10, 'S': 20, 'sigma12': 1, 'sigma13': 1, 'sigma23': 1, 'Lambda': 7, 'theta_eta': 200, 'theta_q': 100}
poly_order_ch = 2, poly_order_ns = 1
Program running time: 1423.552889585495 seconds
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    2.8018e-04    0.00      2.8018e-04    0.00      4.1944e-04    0.00      5.7701e-04    0.00      1.0093e-05    0.00      1.1134e-03    0.00      1.3060e-09    0.00      6.5810e-10    0.00   
0.000313    6.8301e-05    2.04      6.8301e-05    2.04      1.0347e-04    2.02      1.4155e-04    2.03      2.1561e-06    2.23      2.3870e-04    2.22      5.1648e-10    1.34      2.0096e-10    1.71   
0.000156    1.7104e-05    2.00      1.7104e-05    2.00      2.6019e-05    1.99      3.5526e-05    1.99      4.9662e-07    2.12      5.6703e-05    2.07      1.2899e-10    2.00      5.5745e-11    1.85   
0.000078    4.2651e-06    2.00      4.2652e-06    2.00      6.4985e-06    2.00      8.8664e-06    2.00      1.1842e-07    2.07      1.3812e-05    2.04      2.8800e-11    2.16      1.4596e-11    1.93   
0.000039    1.0373e-06    2.04      1.0373e-06    2.04      1.5815e-06    2.04      2.1571e-06    2.04      2.8155e-08    2.07      3.3225e-06    2.06      6.3047e-12    2.19      3.7914e-12    1.94   
"""

"""
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      1.2232e-09    0.00      8.4247e-10    0.00   
0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      7.4928e-10    0.71      2.5503e-10    1.72   
0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      2.0549e-10    1.87      7.1864e-11    1.83   
0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      4.6695e-11    2.14      1.9052e-11    1.92   
0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      1.0201e-11    2.19      4.9096e-12    1.96   


theta_eta = 480
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      1.8084e-09    0.00      8.4247e-10    0.00   
0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      9.6296e-10    0.91      2.5503e-10    1.72   
0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      2.7154e-10    1.83      7.1864e-11    1.83   
0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      6.5055e-11    2.06      1.9052e-11    1.92   
0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      1.4902e-11    2.13      4.9096e-12    1.96   
   
   
   theta_eta = 490
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      1.9875e-09    0.00      8.4247e-10    0.00   
0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      1.0284e-09    0.95      2.5503e-10    1.72   
0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      2.9176e-10    1.82      7.1864e-11    1.83   
0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      7.0668e-11    2.05      1.9052e-11    1.92   
0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      1.6355e-11    2.11      4.9096e-12    1.96   

    theta_eta = 500
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      2.1595e-09    0.00      8.4247e-10    0.00   
0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      1.0912e-09    0.98      2.5503e-10    1.72   
0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      3.1117e-10    1.81      7.1864e-11    1.83   
0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      7.6046e-11    2.03      1.9052e-11    1.92   
0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      1.7735e-11    2.10      4.9096e-12    1.96   

    theta_eta = 500
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      2.1595e-09    0.00      8.4247e-10    0.00   

0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      1.0912e-09    0.98      2.5503e-10    1.72   

0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      3.1117e-10    1.81      7.1864e-11    1.83   

0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      7.6046e-11    2.03      1.9052e-11    1.92   

0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      1.7735e-11    2.10      4.9096e-12    1.96   

    theta_eta = 1000
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      6.3729e-09    0.00      8.4247e-10    0.00   

0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      2.6294e-09    1.28      2.5503e-10    1.72   

0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      7.8650e-10    1.74      7.1864e-11    1.83   

0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      2.0796e-10    1.92      1.9052e-11    1.92   

0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      5.1484e-11    2.01      4.9096e-12    1.96   




"""

"""
2,2


    theta_eta = 500
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2562e-04    0.00      4.2562e-04    0.00      6.5478e-04    0.00      8.8941e-04    0.00      1.6496e-05    0.00      2.0606e-03    0.00      2.1585e-09    0.00      1.0131e-10    0.00   

0.000313    1.0909e-04    1.96      1.0909e-04    1.96      1.7069e-04    1.94      2.3008e-04    1.95      3.3220e-06    2.31      4.2610e-04    2.27      1.0907e-09    0.98      2.4234e-11    2.06   

0.000156    2.8135e-05    1.96      2.8135e-05    1.96      4.4221e-05    1.95      5.9487e-05    1.95      7.5592e-07    2.14      1.0076e-04    2.08      3.1101e-10    1.81      6.0645e-12    2.00   

0.000078    7.1099e-06    1.98      7.1099e-06    1.98      1.1191e-05    1.98      1.5045e-05    1.98      1.7940e-07    2.08      2.4521e-05    2.04      7.5994e-11    2.03      1.5175e-12    2.00   

0.000039    1.7401e-06    2.03      1.7401e-06    2.03      2.7404e-06    2.03      3.6832e-06    2.03      4.2546e-08    2.08      5.8960e-06    2.06      1.7708e-11    2.10      3.7526e-13    2.02   

    theta_eta = 800
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      5.3196e-09    0.00      8.4247e-10    0.00   

0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      2.2449e-09    1.24      2.5503e-10    1.72   

0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      6.6769e-10    1.75      7.1864e-11    1.83   

0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      1.7501e-10    1.93      1.9052e-11    1.92   

0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      4.3064e-11    2.02      4.9096e-12    1.96   

    theta_eta = 1000
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2577e-04    0.00      4.2577e-04    0.00      6.5481e-04    0.00      8.8957e-04    0.00      1.6772e-05    0.00      1.7737e-03    0.00      6.3729e-09    0.00      8.4247e-10    0.00   

0.000313    1.0913e-04    1.96      1.0913e-04    1.96      1.7071e-04    1.94      2.3013e-04    1.95      3.3768e-06    2.31      3.5597e-04    2.32      2.6294e-09    1.28      2.5503e-10    1.72   

0.000156    2.8146e-05    1.95      2.8146e-05    1.95      4.4228e-05    1.95      5.9502e-05    1.95      7.6908e-07    2.13      8.2563e-05    2.11      7.8650e-10    1.74      7.1864e-11    1.83   

0.000078    7.1131e-06    1.98      7.1131e-06    1.98      1.1193e-05    1.98      1.5049e-05    1.98      1.8266e-07    2.07      1.9900e-05    2.05      2.0796e-10    1.92      1.9052e-11    1.92   

0.000039    1.7410e-06    2.03      1.7410e-06    2.03      2.7410e-06    2.03      3.6844e-06    2.03      4.3347e-08    2.08      4.7619e-06    2.06      5.1484e-11    2.01      4.9096e-12    1.96   

theta_eta = 1000
    # theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    4.2582e-04    0.00      4.2582e-04    0.00      6.5489e-04    0.00      8.8968e-04    0.00      1.6773e-05    0.00      1.7739e-03    0.00      6.3746e-09    0.00      8.4255e-10    0.00   

0.000313    1.0918e-04    1.96      1.0918e-04    1.96      1.7080e-04    1.94      2.3025e-04    1.95      3.3781e-06    2.31      3.5612e-04    2.32      2.6312e-09    1.28      2.5511e-10    1.72   

0.000156    2.8201e-05    1.95      2.8201e-05    1.95      4.4314e-05    1.95      5.9618e-05    1.95      7.7040e-07    2.13      8.2709e-05    2.11      7.8825e-10    1.74      7.1942e-11    1.83   

0.000078    7.1679e-06    1.98      7.1679e-06    1.98      1.1279e-05    1.97      1.5165e-05    1.97      1.8399e-07    2.07      2.0047e-05    2.04      2.0971e-10    1.91      1.9129e-11    1.91   

0.000039    1.7958e-06    2.00      1.7958e-06    2.00      2.8275e-06    2.00      3.8006e-06    2.00      4.4676e-08    2.04      4.9091e-06    2.03      5.3233e-11    1.98      4.9871e-12    1.94   

0.000020    4.3750e-07    2.04      4.3755e-07    2.04      6.8912e-07    2.04      9.2615e-07    2.04      1.0716e-08    2.06      1.1826e-06    2.05      1.2988e-11    2.04      1.2854e-12    1.96   

dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   

0.000625    2.8383e-03    0.00      2.8383e-03    0.00      4.1010e-03    0.00      5.7385e-03    0.00      7.1546e-05    0.00      1.6241e-02    0.00      8.2955e-08    0.00      2.1766e-09    0.00   

0.000313    1.4385e-03    0.98      1.4385e-03    0.98      2.1085e-03    0.96      2.9299e-03    0.97      3.3895e-05    1.08      8.5622e-03    0.92      5.0665e-08    0.71      1.3000e-09    0.74   

0.000156    7.4467e-04    0.95      7.4467e-04    0.95      1.1047e-03    0.93      1.5263e-03    0.94      1.8847e-05    0.85      4.3855e-03    0.97      2.8125e-08    0.85      6.9746e-10    0.90   

0.000078    3.7790e-04    0.98      3.7790e-04    0.98      5.6494e-04    0.97      7.7768e-04    0.97      1.0378e-05    0.86      2.1888e-03    1.00      1.4601e-08    0.95      3.5174e-10    0.99   

0.000039    1.8371e-04    1.04      1.8371e-04    1.04      2.7582e-04    1.03      3.7891e-04    1.04      5.2999e-06    0.97      1.0519e-03    1.06      7.1496e-09    1.03      1.6811e-10    1.07   

0.000020    8.2841e-05    1.15      8.2841e-05    1.15      1.2466e-04    1.15      1.7107e-04    1.15      2.4529e-06    1.11      4.7124e-04    1.16      3.2321e-09    1.15      7.4444e-11    1.18   


"""

"""
    theta_eta = 500
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.001250    1.7592e-03    0.00      1.7592e-03    0.00      2.6203e-03    0.00      3.6133e-03    0.00      5.7787e-05    0.00      9.1598e-03    0.00      4.4074e-10    0.00      1.5321e-09    0.00   
0.000625    4.5653e-04    1.95      4.5653e-04    1.95      7.0438e-04    1.90      9.5550e-04    1.92      1.4539e-05    1.99      1.7499e-03    2.39      2.7588e-09    -2.65     6.9588e-10    1.14   
0.000313    1.1828e-04    1.95      1.1828e-04    1.95      1.8563e-04    1.92      2.4988e-04    1.94      2.7884e-06    2.38      3.5614e-04    2.30      1.2771e-09    1.11      2.1055e-10    1.72   
0.000156    3.0646e-05    1.95      3.0646e-05    1.95      4.8310e-05    1.94      6.4901e-05    1.94      6.1783e-07    2.17      8.3162e-05    2.10      3.6322e-10    1.81      5.9384e-11    1.83   
0.000078    7.7981e-06    1.97      7.7981e-06    1.97      1.2310e-05    1.97      1.6528e-05    1.97      1.4528e-07    2.09      2.0218e-05    2.04      9.0217e-11    2.01      1.5717e-11    1.92   
0.000039    1.9544e-06    2.00      1.9544e-06    2.00      3.0865e-06    2.00      4.1432e-06    2.00      3.4992e-08    2.05      4.9586e-06    2.03      2.1741e-11    2.05      4.0623e-12    1.95   
0.000020    4.7610e-07    2.04      4.7609e-07    2.04      7.5191e-07    2.04      1.0093e-06    2.04      8.3611e-09    2.07      1.1953e-06    2.05      5.1261e-12    2.08      1.0427e-12    1.96   

    theta_eta = 500
    theta_q = 144
dt        error phi_1 (L2)Rate    error phi_2 (L2)Rate    error phi_3 (L2)Rate    error phi (L2)  Rate    error u (l2)    Rate    error p (l2)    Rate    error eta (l2)  Rate    error q (l2)    Rate   
0.001250    1.7592e-03    0.00      1.7592e-03    0.00      2.6203e-03    0.00      3.6133e-03    0.00      5.7787e-05    0.00      9.1598e-03    0.00      8.6389e-09    0.00      1.5321e-09    0.00   
0.000625    4.5653e-04    1.95      4.5653e-04    1.95      7.0438e-04    1.90      9.5550e-04    1.92      1.4539e-05    1.99      1.7499e-03    2.39      6.9064e-09    0.32      6.9588e-10    1.14   
0.000313    1.1828e-04    1.95      1.1828e-04    1.95      1.8563e-04    1.92      2.4988e-04    1.94      2.7884e-06    2.38      3.5614e-04    2.30      2.7896e-09    1.31      2.1055e-10    1.72   
0.000156    3.0646e-05    1.95      3.0646e-05    1.95      4.8310e-05    1.94      6.4901e-05    1.94      6.1783e-07    2.17      8.3162e-05    2.10      8.3077e-10    1.75      5.9384e-11    1.83   
0.000078    7.7981e-06    1.97      7.7981e-06    1.97      1.2310e-05    1.97      1.6528e-05    1.97      1.4528e-07    2.09      2.0218e-05    2.04      2.2070e-10    1.91      1.5717e-11    1.92   
0.000039    1.9544e-06    2.00      1.9544e-06    2.00      3.0865e-06    2.00      4.1432e-06    2.00      3.4992e-08    2.05      4.9586e-06    2.03      5.6031e-11    1.98      4.0623e-12    1.95   
0.000020    4.7610e-07    2.04      4.7609e-07    2.04      7.5191e-07    2.04      1.0093e-06    2.04      8.3611e-09    2.07      1.1953e-06    2.05      1.3667e-11    2.04      1.0427e-12    1.96   




"""