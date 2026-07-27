"""
@author: Liu Junjie
@file: solver_ternaryCACNS_DRLM_Firedrake.py
@Date: 2026/3/5 14:17
@email: liujj02999@163.com
"""

import numpy as np
import os

from scipy.optimize import newton

from tqdm import trange

from scipy import io
from mpi4py import MPI
import matplotlib.pyplot as plt
from firedrake import *
import inspect  # print the function name
import time as ttt



def fun_r_init(pde, phi_1, phi_2, phi_3):
    E = assemble(Fun(pde, phi_1, phi_2, phi_3) * dx) + pde.C
    if E < 0:
        print(f'E={E} Root < 0 in fun_r_init')
        return
    return np.sqrt(E)


def fun_f(pde, phi_1, phi_2, phi_3, f1, f2, f3):
    f1.interpolate(fun_1(pde, phi_1, phi_2, phi_3))
    f2.interpolate(fun_2(pde, phi_1, phi_2, phi_3))
    f3.interpolate(fun_3(pde, phi_1, phi_2, phi_3))


def fun_solve_eta_1st(eta_val, pde,
                      eta_now, theta_eta,
                      phi1_1, phi1_2, phi2_1, phi2_2, phi3_1, phi3_2,
                      phi1_star, phi2_star, phi3_star,
                      phi1_now, phi2_now, phi3_now,
                      Fun, fun_1, fun_2, fun_3):
    eta = Constant(float(eta_val))

    phi1_next_expr = phi1_1 + eta * phi1_2
    phi2_next_expr = phi2_1 + eta * phi2_2
    phi3_next_expr = phi3_1 + eta * phi3_2

    integral_of_F = assemble(Fun(pde, phi1_next_expr, phi2_next_expr, phi3_next_expr) * dx)

    # 计算系数 A: A = θ_η - ∫ f1' * g1_2 dx - ∫ f2' * g2_2 dx - ∫ f3' * g3_2 dx
    A_eta_integral_part = assemble((fun_1(pde, phi1_star, phi2_star, phi3_star) * phi1_2 +
                                   fun_2(pde, phi1_star, phi2_star, phi3_star) * phi2_2 +
                                   fun_3(pde, phi1_star, phi2_star, phi3_star) * phi3_2) * dx)
    A_eta = theta_eta - A_eta_integral_part

    B_eta_integral_part = assemble((fun_1(pde, phi1_star, phi2_star, phi3_star) * (phi1_1 - phi1_now) +
                                   fun_2(pde, phi1_star, phi2_star, phi3_star) * (phi2_1 - phi2_now)+
                                   fun_3(pde, phi1_star, phi2_star, phi3_star) * (phi3_1 - phi3_now)) * dx)
    B_eta = -B_eta_integral_part

    C_eta_integral_part = assemble(Fun(pde, phi1_now, phi2_now, phi3_now) * dx)
    C_eta = -theta_eta * float(eta_now) ** 2 - C_eta_integral_part

    residual_value = integral_of_F + A_eta * (eta_val ** 2) + B_eta * eta_val + C_eta

    return residual_value

def fun_solve_eta_2bdf(eta_val,pde,
                       eta_now, eta_old, theta_eta,
                       phi1_1, phi1_2, phi2_1, phi2_2, phi3_1, phi3_2,
                       phi1_star, phi2_star, phi3_star,
                       phi1_now, phi2_now, phi3_now, phi1_old, phi2_old, phi3_old,
                       Fun, fun_1, fun_2, fun_3):
    eta = Constant(float(eta_val))

    phi1_next_expr = phi1_1 + eta * phi1_2
    phi2_next_expr = phi2_1 + eta * phi2_2
    phi3_next_expr = phi3_1 + eta * phi3_2

    integral_of_F = assemble(Fun(pde, phi1_next_expr, phi2_next_expr, phi3_next_expr) * dx)
    A_eta_integral_part = assemble((fun_1(pde, phi1_star, phi2_star, phi3_star) * phi1_2 +
                                   fun_2(pde, phi1_star, phi2_star, phi3_star) * phi2_2 +
                                   fun_3(pde, phi1_star, phi2_star, phi3_star) * phi3_2) * dx)
    A_eta = theta_eta - A_eta_integral_part

    B_eta_integral_part = assemble((fun_1(pde, phi1_star, phi2_star, phi3_star) * (3 * phi1_1 - 4 * phi1_now + phi1_old) +
                                   fun_2(pde, phi1_star, phi2_star, phi3_star) * (3 * phi2_1 - 4 * phi2_now + phi2_old) +
                                   fun_3(pde, phi1_star, phi2_star, phi3_star) * (3 * phi3_1 - 4 * phi3_now + phi3_old)) * dx)
    B_eta = -B_eta_integral_part

    C_eta_integral_part = -4 * assemble(Fun(pde, phi1_now, phi2_now, phi3_now) * dx) + assemble(Fun(pde, phi1_old, phi2_old, phi3_old) * dx)
    C_eta = theta_eta * (-4 * float(eta_now) ** 2 + float(eta_old) ** 2) + C_eta_integral_part

    residual_value = 3 * integral_of_F + 3 * A_eta * (eta_val ** 2) + B_eta * eta_val + C_eta
    return residual_value


def fun_solve_q_1st(q_now,theta_q,eta_next,dt,Re,phi1,phi2,phi3,phi1_star,phi2_star,phi3_star,mu1,mu2,mu3,u1,u2,u_star,u_now):
    A = theta_q + 1/2 * assemble(inner(u2, u2) * dx) +float(dt)/Re * assemble(inner(grad(u2), grad(u2)) * dx)
    B = - assemble(inner((u1-u_now), u2) * dx) \
        - float(dt) * eta_next * assemble((inner(phi1*grad(mu1), u2) + inner(phi2*grad(mu2),u2) + inner(phi3*grad(mu3),u2)) * dx) \
        - float(dt) * assemble(inner(dot(u_star, nabla_grad(u_star)), u1) * dx)
    C = - theta_q * float(q_now) ** 2 - 1/2 * assemble(inner((u1 - u_now), (u1 - u_now)) * dx) \
        - float(dt) * eta_next * assemble((inner(div(u_star * phi1_star),mu1) + inner(div(u_star * phi2_star),mu2) + inner(div(u_star * phi3_star),mu3)) * dx)\
        - float(dt) * eta_next * assemble((inner(phi1 * grad(mu1), u1) + inner(phi2 * grad(mu2), u1) + inner(phi3 * grad(mu3), u1)) * dx)
    return float(A),float(B),float(C)
    # return A,B,C

def fun_solve_q_2bdf(q_now,q_old,theta_q,eta_next,dt,Re,phi1,phi2,phi3,phi1_star,phi2_star,phi3_star,mu1,mu2,mu3,u1,u2,u_star,u_now,u_old):
    A = 3 * theta_q + 3/2 * assemble(inner(u2, u2) * dx) + 2 * float(dt)/Re * assemble(inner(grad(u2), grad(u2)) * dx)
    B = - assemble(inner((3 * u1 - 4 * u_now + u_old), u2) * dx) \
        - 2 * float(dt) * eta_next * assemble((inner(phi1*grad(mu1), u2) + inner(phi2*grad(mu2),u2) + inner(phi3*grad(mu3),u2)) * dx) \
        - 2 * float(dt) * assemble(inner(dot(u_star, nabla_grad(u_star)), u1) * dx)
    C = theta_q * (-4 * float(q_now) ** 2 + float(q_old) ** 2) - 2 * assemble(inner((u1 - u_now), (u1 - u_now)) * dx) + 1/2 * assemble(inner((u1 - u_old), (u1 - u_old)) * dx)\
        - 2 * float(dt) * eta_next * assemble((inner(div(u_star * phi1_star),mu1) + inner(div(u_star * phi2_star),mu2) + inner(div(u_star * phi3_star),mu3)) * dx)\
        - 2 * float(dt) * eta_next * assemble((inner(phi1 * grad(mu1), u1) + inner(phi2 * grad(mu2), u1) + inner(phi3 * grad(mu3), u1)) * dx)
    return float(A), float(B), float(C)
    # return A,B,C


def Fun(pde, phi_1, phi_2, phi_3):
    F = (pde.Sigma1 / 2 * phi_1 ** 2 * (1 - phi_1) ** 2
         + pde.Sigma2 / 2 * phi_2 ** 2 * (1 - phi_2) ** 2
         + pde.Sigma3 / 2 * phi_3 ** 2 * (1 - phi_3) ** 2
         + 3 * pde.Lambda * phi_1 ** 2 * phi_2 ** 2 * phi_3 ** 2)
    return F

def fun_1(pde, phi_1, phi_2, phi_3):
    f1 = (pde.Sigma1 * phi_1 * (phi_1 - 1) ** 2
          + (pde.Sigma1 * phi_1 ** 2 * (2 * phi_1 - 2)) / 2
          + 6 * pde.Lambda * phi_1 * phi_2 ** 2 * phi_3 ** 2)
    return f1

def fun_2(pde, phi_1, phi_2, phi_3):
    f2 = (pde.Sigma2 * phi_2 * (phi_2 - 1) ** 2
          + (pde.Sigma2 * phi_2 ** 2 * (2 * phi_2 - 2)) / 2
          + 6 * pde.Lambda * phi_1 ** 2 * phi_2 * phi_3 ** 2)
    return f2

def fun_3(pde, phi_1, phi_2, phi_3):
    f3 = (pde.Sigma3 * phi_3 * (phi_3 - 1) ** 2
          + (pde.Sigma3 * phi_3 ** 2 * (2 * phi_3 - 2)) / 2
          + 6 * pde.Lambda * phi_1 ** 2 * phi_2 ** 2 * phi_3)
    return f3

def get_rhs_1st(pde, dt, phi_now, u_now, f, Sigma, beta_star, mean_fb):
    dx = Measure("dx", domain=phi_now.function_space().mesh())
    return (phi_now / dt,
            pde.M * pde.S * phi_now,
            -div(u_now * phi_now),
            12 * pde.M / Sigma * ((f + beta_star) - mean_fb))

def get_rhs_2bdf(pde, dt, phi_now, phi_old, u_now, u_old, f, Sigma, beta_star, mean_fb):
    dx = Measure("dx", domain=phi_now.function_space().mesh())
    u_star = 2 * u_now - u_old
    phi_star = 2 * phi_now - phi_old
    return ((4 * phi_now - phi_old) / (2 * dt), pde.M * pde.S * (2 * phi_now - phi_old),\
        - div(u_star * phi_star), 12 * pde.M / Sigma * ((f + beta_star) - mean_fb))

def calculate_energy_1st(mass_file, energy_file, pde, t, phi_1, phi_2, phi_3, u, eta, q):
    epsilon = pde.epsilon
    Sigma1, Sigma2, Sigma3 = pde.Sigma1, pde.Sigma2, pde.Sigma3
    theta_eta = pde.theta_eta
    theta_q = pde.theta_q

    energy_velocity = assemble(0.5 * inner(u, u) * dx)

    grad_energy = (Sigma1 * inner(grad(phi_1), grad(phi_1)) + Sigma2 * inner(grad(phi_2), grad(phi_2)) + Sigma3 * inner(grad(phi_3), grad(phi_3)))

    energy_linear = assemble(3.0 / 8.0 * epsilon**2 * grad_energy * dx)

    energy_nonlinear = assemble(12.0 * Fun(pde, phi_1, phi_2, phi_3) * dx)

    energy_original = (energy_velocity + energy_linear + energy_nonlinear)

    energy_eta = 12.0 * theta_eta * (float(eta)**2 - 1.0)
    energy_q = theta_q * (float(q)**2 - 1.0)

    energy_modified = energy_original + energy_eta + energy_q

    mass1 = assemble(phi_1 * dx)
    mass2 = assemble(phi_2 * dx)
    mass3 = assemble(phi_3 * dx)

    mass_file.write(f"{t:14.6e}  {mass1:.8f}  {mass2:.8f}  {mass3:.8f}\n")
    mass_file.flush()

    energy_file.write(
        f"{t:14.6e}  "
        f"{energy_original:.8f}  "
        f"{energy_modified:.8f}  "
        f"{energy_eta:.8f}   "
        f"{energy_q:.8f}   "
        f"{float(eta):.6f}   "
        f"{float(q):.6f}\n"
    )
    energy_file.flush()


def calculate_original_quantities(pde, phi_1, phi_2, phi_3, u):
    epsilon = pde.epsilon
    Sigma1, Sigma2, Sigma3 = pde.Sigma1, pde.Sigma2, pde.Sigma3

    energy_velocity = assemble(0.5 * inner(u, u) * dx)

    grad_energy = (Sigma1 * inner(grad(phi_1), grad(phi_1)) + Sigma2 * inner(grad(phi_2), grad(phi_2)) + Sigma3 * inner(grad(phi_3), grad(phi_3)))

    energy_linear = assemble(
        3.0 / 8.0 * epsilon**2 * grad_energy * dx
    )

    energy_nonlinear = assemble(12.0 * Fun(pde, phi_1, phi_2, phi_3) * dx)

    energy_original = (energy_velocity + energy_linear + energy_nonlinear)

    return energy_original

def calculate_energy_BDF(mass_file, energy_file, pde, t,
    eta_now, eta_old, q_now, q_old,
    phi_1_now, phi_2_now, phi_3_now, u_now,
    phi_1_old, phi_2_old, phi_3_old, u_old,
    ):

    epsilon = pde.epsilon
    Sigma1, Sigma2, Sigma3 = pde.Sigma1, pde.Sigma2, pde.Sigma3
    S = pde.S
    theta_eta = pde.theta_eta
    theta_q = pde.theta_q

    E_new = calculate_original_quantities(pde, phi_1_now, phi_2_now, phi_3_now, u_now)

    E_old = calculate_original_quantities(pde, phi_1_old, phi_2_old, phi_3_old, u_old)

    grad_diff = (
            Sigma1 * inner(grad(phi_1_now - phi_1_old), grad(phi_1_now - phi_1_old))
            + Sigma2 * inner(grad(phi_2_now - phi_2_old), grad(phi_2_now - phi_2_old))
            + Sigma3 * inner(grad(phi_3_now - phi_3_old), grad(phi_3_now - phi_3_old))
    )

    modified_linear = assemble(3.0 / 8.0 * epsilon ** 2 * grad_diff * dx)

    stable_term = (
            Sigma1 * (phi_1_now - phi_1_old) ** 2
            + Sigma2 * (phi_2_now - phi_2_old) ** 2
            + Sigma3 * (phi_3_now - phi_3_old) ** 2
    )

    modified_stable = assemble(S / 2.0 * stable_term * dx)

    energy_eta = 12.0 * theta_eta * (1.5 * float(eta_now) ** 2 - 0.5 * float(eta_old) ** 2 - 1.0)

    energy_q = theta_q * (1.5 * float(q_now) ** 2 - 0.5 * float(q_old) ** 2 - 1.0)

    energy_modified = (1.5 * E_new - 0.5 * E_old + modified_linear + modified_stable + energy_eta + energy_q)

    mass1 = assemble(phi_1_now * dx)
    mass2 = assemble(phi_2_now * dx)
    mass3 = assemble(phi_3_now * dx)

    mass_file.write(f"{t:14.6e}  {mass1:.8f}  {mass2:.8f}  {mass3:.8f}\n")
    mass_file.flush()

    energy_file.write(
        f"{t:14.6e}  "
        f"{E_new:.8f}  "
        f"{energy_modified:.8f}  "
        f"{energy_eta:.8f}   "
        f"{energy_q:.8f}   "
        f"{float(eta_now):.6f}   "
        f"{float(q_now):.6f}\n"
    )
    energy_file.flush()

def ternaryCACNS_2D_solve_DRLM_1st(pde, P_time, phi_function_space, p_function_space, u_function_space, NS_function_space, option):
    """DRLM 1st-order backward Euler FEM solver for 2D ternary Cahn-Hilliard equation"""

    # 获取当前函数名并提取'sav_xxx'部分
    current_func_name = inspect.currentframe().f_code.co_name
    index = current_func_name.find('DRLM_')
    energy_suffix = current_func_name[index:] if index != -1 else 'DRLM_unknown'

    # Paths for saving error, runtime, and energy data
    pathError = f'{pde.name}/ErrorTest'
    pathRun = f'{pde.name}/Run_{energy_suffix}'
    pathEnergy = f'{pde.name}/Energy_{energy_suffix}'  # 动态生成路径后缀

    # Define trial and test functions
    phi_trial = TrialFunction(phi_function_space)
    phi_test = TestFunction(phi_function_space)

    # Unpack time parameters
    dt, t0, final, tsave = P_time
    nplots = int(round((final - t0) / dt))  # Total number of time steps
    nsave = int(round(tsave / dt))  # Save interval in steps

    dt = Constant(dt)  # Convert dt to Firedrake Constant

    # Initial condition
    pde.t.assign(t0)

    # NS 变量
    u_now = Function(u_function_space, name="u")
    p_now = Function(p_function_space, name="p")
    u_next = Function(u_function_space)
    p_next = Function(p_function_space)
    u_now.interpolate(pde.u_init)
    p_now.assign(pde.p_init)

    phi_1_now = Function(phi_function_space, name="phi_1")
    phi_2_now = Function(phi_function_space, name="phi_2")
    phi_3_now = Function(phi_function_space, name="phi_3")
    phi_1_now.interpolate(pde.phi_1_init)  # Set initial phi from exact solution
    phi_2_now.interpolate(pde.phi_2_init)  # Set initial phi from exact solution
    phi_3_now.interpolate(pde.phi_3_init)  # Set initial phi from exact solution

    mu_1_now = Function(phi_function_space, name="mu_1")
    mu_2_now = Function(phi_function_space, name="mu_2")
    mu_3_now = Function(phi_function_space, name="mu_3")

    # mu_now.interpolate(div(grad(pde.phi_exact)))  # Set initial phi from exact solution
    eta_now = Constant(1.0)
    q_now = Constant(1.0)
    eta_next = Constant(1.0)
    q_next = Constant(1.0)

    theta_eta = pde.theta_eta
    theta_q = pde.theta_q

    # theta_eta = 500  # 1000 best
    # theta_q = 144

    rhs_phi_1_fun = Function(phi_function_space)
    rhs_phi_2_fun = Function(phi_function_space)
    rhs_phi_3_fun = Function(phi_function_space)

    f_fun = Function(u_function_space)  # 这是关键：NS forcing 必须是 Function

    time = t0
    if option['saveflag']:
        os.makedirs(pathRun, exist_ok=True)

        vtk_phi1 = VTKFile(os.path.join(pathRun, "phi1.pvd"))
        vtk_phi2 = VTKFile(os.path.join(pathRun, "phi2.pvd"))
        vtk_phi3 = VTKFile(os.path.join(pathRun, "phi3.pvd"))
        vtk_u = VTKFile(os.path.join(pathRun, "u.pvd"))

        vtk_phi1.write(phi_1_now, time=time)
        vtk_phi2.write(phi_2_now, time=time)
        vtk_phi3.write(phi_3_now, time=time)
        vtk_u.write(u_now, time=time)

    if option['energyflag']:
        os.makedirs(pathEnergy, exist_ok=True)
        mass_path = os.path.join(pathEnergy, f"mass_dt_{float(dt)}.txt")
        energy_path = os.path.join(pathEnergy, f"energy_dt_{float(dt)}.txt")

        mass_file = open(mass_path, 'w')
        energy_file = open(energy_path, 'w')

        calculate_energy_1st(mass_file, energy_file, pde, time, phi_1_now, phi_2_now, phi_3_now, u_now, eta_now, q_now)

    # ternary CAC weak form (left-hand side)
    # ternaryCAC_weak_form_lhs = (
    #         inner(phi_test, phi_trial) / dt * dx
    #         + 3 / 4 * pde.M * pde.epsilon ** 2 * inner(grad(phi_test), grad(phi_trial)) * dx
    #         + pde.M * pde.S * inner(phi_test, phi_trial) * dx
    # )

    ternaryCAC_weak_form_lhs = (
            inner(phi_test, phi_trial) / dt * dx
            + 3 / 4 * pde.M * pde.epsilon ** 2 * inner(grad(phi_test), grad(phi_trial)) * dx
    )

    if float(pde.S) != 0.0:
        ternaryCAC_weak_form_lhs += pde.M * pde.S * inner(phi_test, phi_trial) * dx

    # Pre-compute the system matrices (stationary components)
    ternaryCAC_assembled_system_matrix = assemble(ternaryCAC_weak_form_lhs)

    if hasattr(pde, 'compute_rhs'):
        pde.compute_rhs()

        rhs_phi_1_fun.project(pde.rhs_phi_1)
        rhs_phi_2_fun.project(pde.rhs_phi_2)
        rhs_phi_3_fun.project(pde.rhs_phi_3)

        f_fun.project(pde.f)

    f1 = Function(phi_function_space)
    f2 = Function(phi_function_space)
    f3 = Function(phi_function_space)

    u_p_1 = Function(NS_function_space)
    u_p_2 = Function(NS_function_space)

    phi_1_next = Function(phi_function_space)
    phi_2_next = Function(phi_function_space)
    phi_3_next = Function(phi_function_space)
    phi_11_next = Function(phi_function_space)
    phi_12_next = Function(phi_function_space)
    phi_21_next = Function(phi_function_space)
    phi_22_next = Function(phi_function_space)
    phi_31_next = Function(phi_function_space)
    phi_32_next = Function(phi_function_space)
    mu_1_next = Function(phi_function_space)
    mu_2_next = Function(phi_function_space)
    mu_3_next = Function(phi_function_space)

    mesh = phi_function_space.mesh()
    dxm = Measure("dx", domain=mesh)
    Vol = assemble(Constant(1.0) * dxm)

    mean_fb1 = Constant(0.0)  # mean(f1+beta_star)
    mean_fb2 = Constant(0.0)  # mean(f2+beta_star)
    mean_fb3 = Constant(0.0)  # mean(f3+beta_star)

    beta_star = -pde.SigmaT * (f1 / pde.Sigma1 + f2 / pde.Sigma2 + f3 / pde.Sigma3)
    mean_fb1.assign(assemble((f1 + beta_star) * dxm) / Vol)
    mean_fb2.assign(assemble((f2 + beta_star) * dxm) / Vol)
    mean_fb3.assign(assemble((f3 + beta_star) * dxm) / Vol)
    g1_sub1rhs1, g1_sub1rhs2, g1_sub2rhs1, g1_sub2rhs2 = get_rhs_1st(
        pde, dt, phi_1_now, u_now, f1, pde.Sigma1, beta_star, mean_fb1
    )
    g2_sub1rhs1, g2_sub1rhs2, g2_sub2rhs1, g2_sub2rhs2 = get_rhs_1st(
        pde, dt, phi_2_now, u_now, f2, pde.Sigma2, beta_star, mean_fb2
    )
    g3_sub1rhs1, g3_sub1rhs2, g3_sub2rhs1, g3_sub2rhs2 = get_rhs_1st(
        pde, dt, phi_3_now, u_now, f3, pde.Sigma3, beta_star, mean_fb3
    )

    # Right-hand side components
    g1_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g1_sub1rhs1 + g1_sub1rhs2 + rhs_phi_1_fun) * dx
    g1_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g1_sub2rhs1 - g1_sub2rhs2) * dx
    g2_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g2_sub1rhs1 + g2_sub1rhs2 + rhs_phi_2_fun) * dx
    g2_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g2_sub2rhs1 - g2_sub2rhs2) * dx
    g3_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g3_sub1rhs1 + g3_sub1rhs2 + rhs_phi_3_fun) * dx
    g3_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g3_sub2rhs1 - g3_sub2rhs2) * dx

    cac_solver_parameters = {
        "ksp_type": "cg",
        "ksp_rtol": 1e-8,
        "ksp_atol": 1e-10,
        "ksp_max_it": 200,
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
    }

    # cac_solver_parameters = {
    #     "ksp_type": "cg",
    #     "ksp_rtol": 1e-12,
    #     "ksp_atol": 1e-14,
    #     "ksp_max_it": 1000,
    #     "pc_type": "hypre",
    #     "pc_hypre_type": "boomeramg",
    # }

    CAC_problem_g1_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g1_ternaryCAC_weak_form_rhs_sub1,
                                                phi_11_next)
    CAC_problem_g1_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g1_ternaryCAC_weak_form_rhs_sub2,
                                                phi_12_next)
    CAC_problem_g2_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g2_ternaryCAC_weak_form_rhs_sub1,
                                                phi_21_next)
    CAC_problem_g2_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g2_ternaryCAC_weak_form_rhs_sub2,
                                                phi_22_next)
    CAC_problem_g3_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g3_ternaryCAC_weak_form_rhs_sub1,
                                                phi_31_next)
    CAC_problem_g3_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g3_ternaryCAC_weak_form_rhs_sub2,
                                                phi_32_next)

    CAC_solver_g1_1 = LinearVariationalSolver(CAC_problem_g1_1, solver_parameters=cac_solver_parameters)
    CAC_solver_g1_2 = LinearVariationalSolver(CAC_problem_g1_2, solver_parameters=cac_solver_parameters)
    CAC_solver_g2_1 = LinearVariationalSolver(CAC_problem_g2_1, solver_parameters=cac_solver_parameters)
    CAC_solver_g2_2 = LinearVariationalSolver(CAC_problem_g2_2, solver_parameters=cac_solver_parameters)
    CAC_solver_g3_1 = LinearVariationalSolver(CAC_problem_g3_1, solver_parameters=cac_solver_parameters)
    CAC_solver_g3_2 = LinearVariationalSolver(CAC_problem_g3_2, solver_parameters=cac_solver_parameters)

    u_trial, p_trial = TrialFunctions(NS_function_space)  # Trial functions
    u_test, p_test = TestFunctions(NS_function_space)  # Test functions


    ns_utemp_lhs = (inner(u_trial / dt, u_test) * dx + 1 / pde.Re * inner(grad(u_trial), grad(u_test)) * dx) - inner(p_trial, div(u_test)) * dx + inner(div(u_trial), p_test) * dx
    nullspace = MixedVectorSpaceBasis(NS_function_space, [NS_function_space.sub(0), VectorSpaceBasis(constant=True)])

    case_name = getattr(pde, 'case_name', 'default')

    ## ex02
    if case_name == 'ex08':
        ns_u1_rhs = inner(u_now / dt + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx \
                    + inner(pde.g * phi_3_next, u_test) * dx
    # elif case_name == 'ex09':
    #     rho_mix = pde.rho1 * phi_1_next + pde.rho2 * phi_2_next + pde.rho3 * phi_3_next
    #     buoyancy = (rho_mix - pde.rho_c) * pde.g
    #
    #     ns_u1_rhs = inner(u_now / dt + f_fun, u_test) * dx \
    #                 - eta_next * inner(phi_1_next * grad(mu_1_next)
    #                                    + phi_2_next * grad(mu_2_next)
    #                                    + phi_3_next * grad(mu_3_next), u_test) * dx \
    #                 + inner(buoyancy, u_test) * dx
    elif case_name in ['ex07', 'ex09']:
        rho_mix = (
                pde.rho1 * phi_1_next
                + pde.rho2 * phi_2_next
                + pde.rho3 * phi_3_next
        )

        buoyancy = (rho_mix - pde.rho_star) * pde.g
        # cap_scale = Constant(1)
        # ns_u1_rhs = inner(u_now / dt + f_fun, u_test) * dx \
        #             - cap_scale * eta_next * inner(
        #     phi_1_next * grad(mu_1_next)
        #     + phi_2_next * grad(mu_2_next)
        #     + phi_3_next * grad(mu_3_next),
        #     u_test
        # ) * dx

        ns_u1_rhs = inner(u_now / dt + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx \
                    + inner(buoyancy, u_test) * dx
    else:
        ns_u1_rhs = inner(u_now / dt + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx

    # ns_u2_rhs = inner(- dot(u_now, grad(u_now)), u_test) * dx
    ns_u2_rhs = inner(-dot(u_now, nabla_grad(u_now)), u_test) * dx

    dim = NS_function_space.mesh().geometric_dimension()
    zero_vec = Constant((0.0,) * dim)

    bcs = DirichletBC(NS_function_space.sub(0), zero_vec, "on_boundary")

    if hasattr(pde, 'compute_rhs'):
        # 精确解边界条件
        bcs_u = DirichletBC(NS_function_space.sub(0), pde.u_exact, "on_boundary")

    # elif case_name == 'ex05':
    #     bc_u_bottom = DirichletBC(
    #         NS_function_space.sub(0).sub(0),
    #         Constant(0.0), 1
    #     )
    #     bc_v_bottom = DirichletBC(
    #         NS_function_space.sub(0).sub(1),
    #         Constant(0.0), 1
    #     )
    #     bc_u_top = DirichletBC(
    #         NS_function_space.sub(0).sub(0),
    #         Constant(0.0), 2
    #     )
    #     bc_v_top = DirichletBC(
    #         NS_function_space.sub(0).sub(1),
    #         Constant(0.0), 2
    #     )
    #     bcs_u = [bc_u_bottom, bc_v_bottom, bc_u_top, bc_v_top]
    #     bcs = bcs_u
    elif case_name == 'ex06':
        # 剪切流：上下边界给定水平速度，竖直速度为 0
        bc_u_bottom = DirichletBC(
            NS_function_space.sub(0).sub(0), pde.u_bottom_val, 1
        )
        bc_u_top = DirichletBC(
            NS_function_space.sub(0).sub(0), pde.u_top_val, 2
        )

        bc_v_bottom = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 1
        )
        bc_v_top = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 2
        )

        bcs_u = [bc_u_bottom, bc_u_top, bc_v_bottom, bc_v_top]
        bcs = bcs_u
    elif case_name == 'ex07':
        # KHI: x-periodic, no-slip only on y-boundaries.
        bc_u_bottom = DirichletBC(
            NS_function_space.sub(0).sub(0), Constant(0.0), 1
        )
        bc_v_bottom = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 1
        )
        bc_u_top = DirichletBC(
            NS_function_space.sub(0).sub(0), Constant(0.0), 2
        )
        bc_v_top = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 2
        )

        bcs_u = [bc_u_bottom, bc_v_bottom, bc_u_top, bc_v_top]
        bcs = bcs_u
    else:
        # 全边界零速度
        bcs_u = DirichletBC(NS_function_space.sub(0), zero_vec, "on_boundary")

    ns_up_1 = LinearVariationalProblem(ns_utemp_lhs, ns_u1_rhs, u_p_1,bcs=bcs_u)
    ns_up_2 = LinearVariationalProblem(ns_utemp_lhs, ns_u2_rhs, u_p_2,bcs=bcs)

    ns_solver_parameters = {
        "snes_type": "ksponly",
        "mat_type": "aij",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    ns_up_1_solver = LinearVariationalSolver(ns_up_1, solver_parameters=ns_solver_parameters, nullspace=nullspace)
    ns_up_2_solver = LinearVariationalSolver(ns_up_2, solver_parameters=ns_solver_parameters, nullspace=nullspace)
    # ns_up_1_solver = LinearVariationalSolver(ns_up_1, nullspace=nullspace)
    # ns_up_2_solver = LinearVariationalSolver(ns_up_2, nullspace=nullspace)

    u1, p1 = u_p_1.subfunctions
    u2, p2 = u_p_2.subfunctions

    for nt in trange(nplots):
        phi_1_star = phi_1_now
        phi_2_star = phi_2_now
        phi_3_star = phi_3_now

        u_star = u_now

        fun_f(pde, phi_1_star, phi_2_star, phi_3_star, f1, f2, f3)

        time = float(t0 + (nt + 1) * dt)
        pde.t.assign(time)  # Update time in exact solution

        if hasattr(pde, 'compute_rhs'):
            pde.compute_rhs()

            # 把 UFL 表达式投影/插值到 Function 容器里（确保 form 看到更新）
            rhs_phi_1_fun.project(pde.rhs_phi_1)
            rhs_phi_2_fun.project(pde.rhs_phi_2)
            rhs_phi_3_fun.project(pde.rhs_phi_3)

            f_fun.project(pde.f)

        beta_star = -pde.SigmaT * (f1 / pde.Sigma1 + f2 / pde.Sigma2 + f3 / pde.Sigma3)
        mean_fb1.assign(assemble((f1 + beta_star) * dxm) / Vol)
        mean_fb2.assign(assemble((f2 + beta_star) * dxm) / Vol)
        mean_fb3.assign(assemble((f3 + beta_star) * dxm) / Vol)
        g1_sub1rhs1, g1_sub1rhs2, g1_sub2rhs1, g1_sub2rhs2 = get_rhs_1st(
            pde, dt, phi_1_now, u_now, f1, pde.Sigma1, beta_star, mean_fb1
        )
        g2_sub1rhs1, g2_sub1rhs2, g2_sub2rhs1, g2_sub2rhs2 = get_rhs_1st(
            pde, dt, phi_2_now, u_now, f2, pde.Sigma2, beta_star, mean_fb2
        )
        g3_sub1rhs1, g3_sub1rhs2, g3_sub2rhs1, g3_sub2rhs2 = get_rhs_1st(
            pde, dt, phi_3_now, u_now, f3, pde.Sigma3, beta_star, mean_fb3
        )

        CAC_solver_g1_1.solve()
        CAC_solver_g1_2.solve()
        CAC_solver_g2_1.solve()
        CAC_solver_g2_2.solve()
        CAC_solver_g3_1.solve()
        CAC_solver_g3_2.solve()

        eta_initial_guess = 1.0

        eta_next_val = newton(
            # lambda 函数的写法和之前一样
            lambda eta_from_scipy: fun_solve_eta_1st(
                eta_from_scipy,
                pde, eta_now, theta_eta,
                phi_11_next, phi_12_next, phi_21_next, phi_22_next, phi_31_next, phi_32_next,
                phi_1_star, phi_2_star, phi_3_star,
                phi_1_now, phi_2_now, phi_3_now,
                Fun, fun_1, fun_2, fun_3
            ),
            # 初始猜测值
            eta_initial_guess
        )
        eta_next.assign(float(eta_next_val))
        # Update solutions
        phi_1_next.assign(phi_11_next + eta_next * phi_12_next)
        phi_2_next.assign(phi_21_next + eta_next * phi_22_next)
        phi_3_next.assign(phi_31_next + eta_next * phi_32_next)

        # 直接算mu
        mu_1_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma1 * div(grad(phi_1_next))
                + 12 * eta_next * (f1 + beta_star)
                + pde.S * pde.Sigma1 * (phi_1_next - phi_1_now)
        )
        mu_2_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma2 * div(grad(phi_2_next))
                + 12 * eta_next * (f2 + beta_star)
                + pde.S * pde.Sigma2 * (phi_2_next - phi_2_now)
        )
        mu_3_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma3 * div(grad(phi_3_next))
                + 12 * eta_next * (f3 + beta_star)
                + pde.S * pde.Sigma3 * (phi_3_next - phi_3_now)
        )

        mu_1_next.project(mu_1_expr)
        mu_2_next.project(mu_2_expr)
        mu_3_next.project(mu_3_expr)

        ns_up_1_solver.solve()
        ns_up_2_solver.solve()

        # dxm = Measure("dx", domain=mesh)
        # Vol = assemble(Constant(1.0) * dxm)
        #
        # # p1去均值
        # mean_p1 = assemble(p1 * dxm) / Vol
        # p1.assign(p1 - mean_p1)
        #
        # mean_p2 = assemble(p2 * dxm) / Vol
        # p2.assign(p2 - mean_p2)

        A, B, C = fun_solve_q_1st(q_now, theta_q, eta_next, dt, pde.Re, phi_1_next, phi_2_next, phi_3_next, phi_1_star,
                                  phi_2_star, phi_3_star, mu_1_next, mu_2_next, mu_3_next, u1, u2, u_star, u_now)

        discriminant = B ** 2 - 4 * A * C
        if discriminant < 0:
            error('判别式小于零，方程无实数解！')

        disc = sqrt(discriminant)

        if B >= 0:
            qtmp = -0.5 * (B + disc)
        else:
            qtmp = -0.5 * (B - disc)

        q_sol1 = qtmp / A
        q_sol2 = C / qtmp

        if abs(q_sol1 - 1.0) <= abs(q_sol2 - 1.0):
            q = q_sol1
        else:
            q = q_sol2

        q_next.assign(float(q))

        # u_next.interpolate(u1 + q_next * u2)
        # p_next.interpolate(p1 + q_next * p2)
        u_next.project(u1 + q_next * u2)
        p_next.project(p1 + q_next * p2)

        # mean_p = assemble(p_next * dxm) / Vol
        # p_next.assign(p_next - mean_p)

        u_now.assign(u_next)
        p_now.assign(p_next)

        # Prepare for next iteration
        phi_1_now.assign(phi_1_next)
        phi_2_now.assign(phi_2_next)
        phi_3_now.assign(phi_3_next)
        mu_1_now.assign(mu_1_next)
        mu_2_now.assign(mu_2_next)
        mu_3_now.assign(mu_3_next)
        eta_now.assign(eta_next)
        q_now.assign(q_next)

        if option['energyflag']:
            calculate_energy_1st(mass_file, energy_file, pde, time, phi_1_now, phi_2_now, phi_3_now, u_now, eta_now,
                                 q_now)

        # Save and output
        if 0 == (nt + 1) % nsave:
            if option['printflag']:
                print(f't={time:.4f}/{float(final):.3f}, dt={float(dt):.4e}, eta={float(eta_now):6f}, q={float(q_now):6f}')

            if option['saveflag']:
                vtk_phi1.write(phi_1_now, time=time)
                vtk_phi2.write(phi_2_now, time=time)
                vtk_phi3.write(phi_3_now, time=time)
                vtk_u.write(u_now, time=time)


    # Final data saving
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        if option['savefinal']:
            name = f'phi_epsilon{pde.epsilon}_M{pde.M}_dt{float(dt)}'
            if not os.path.exists(pathError):
                os.makedirs(pathError)

    if option['energyflag']:
        mass_file.close()
        energy_file.close()

    return phi_1_next, phi_2_next, phi_3_next, mu_1_next, mu_2_next, mu_3_next, u_next, p_next, eta_next, q_next

def ternaryCACNS_2D_solve_DRLM_2bdf(pde, P_time, phi_function_space, p_function_space, u_function_space, NS_function_space, option):
    """DRLM 2nd-order BDF FEM solver for 2D ternary Cahn-Hilliard equation"""

    # 获取当前函数名并提取'sav_xxx'部分
    current_func_name = inspect.currentframe().f_code.co_name
    index = current_func_name.find('DRLM_')
    energy_suffix = current_func_name[index:] if index != -1 else 'DRLM_unknown'

    # Paths for saving error, runtime, and energy data
    pathError = f'{pde.name}/ErrorTest'
    pathRun = f'{pde.name}/Run_{energy_suffix}'
    pathEnergy = f'{pde.name}/Energy_{energy_suffix}'  # 动态生成路径后缀

    # Define trial and test function
    phi_trial = TrialFunction(phi_function_space)
    phi_test = TestFunction(phi_function_space)

    # Unpack time parameters
    dt, t0, final, tsave = P_time
    nplots = int(round((final - t0) / dt))  # Total number of time steps
    nsave = int(round(tsave / dt))  # Save interval in steps

    dt = Constant(dt)  # Convert dt to Firedrake Constant
    pde.t.assign(t0)

    # NS 变量
    u_old = Function(u_function_space, name="u")
    p_old = Function(p_function_space, name="p")
    u_next = Function(u_function_space)
    p_next = Function(p_function_space)
    u_old.interpolate(pde.u_init)
    p_old.assign(pde.p_init)

    # Initial condition
    phi_1_old = Function(phi_function_space, name="phi_1")
    phi_2_old = Function(phi_function_space, name="phi_2")
    phi_3_old = Function(phi_function_space, name="phi_3")
    # mu_old= Function(phi_function_space, name="mu")
    phi_1_old.interpolate(pde.phi_1_init)  # Set initial phi from exact solution
    phi_2_old.interpolate(pde.phi_2_init)  # Set initial phi from exact solution
    phi_3_old.interpolate(pde.phi_3_init)  # Set initial phi from exact solution

    mu_1_old = Function(phi_function_space, name="mu_1")
    mu_2_old = Function(phi_function_space, name="mu_2")
    mu_3_old = Function(phi_function_space, name="mu_3")

    eta_old = Constant(1.0)
    q_old = Constant(1.0)
    eta_next = Constant(1.0)
    q_next = Constant(1.0)

    theta_eta = pde.theta_eta
    theta_q = pde.theta_q

    phi_1_out = Function(phi_function_space)
    phi_2_out = Function(phi_function_space)
    phi_3_out = Function(phi_function_space)
    u_out = Function(u_function_space)

    phi_1_out.assign(phi_1_old)
    phi_2_out.assign(phi_2_old)
    phi_3_out.assign(phi_3_old)
    u_out.assign(u_old)

    time = t0
    if option['saveflag']:
        os.makedirs(pathRun, exist_ok=True)

        vtk_phi1 = VTKFile(os.path.join(pathRun, "phi1.pvd"))
        vtk_phi2 = VTKFile(os.path.join(pathRun, "phi2.pvd"))
        vtk_phi3 = VTKFile(os.path.join(pathRun, "phi3.pvd"))
        vtk_u = VTKFile(os.path.join(pathRun, "u.pvd"))

        vtk_phi1.write(phi_1_out, time=time)
        vtk_phi2.write(phi_2_out, time=time)
        vtk_phi3.write(phi_3_out, time=time)
        vtk_u.write(u_out, time=time)

    if option['energyflag']:
        os.makedirs(pathEnergy, exist_ok=True)
        mass_path = os.path.join(pathEnergy, f"mass_dt_{float(dt)}.txt")
        energy_path = os.path.join(pathEnergy, f"energy_dt_{float(dt)}.txt")

        mass_file = open(mass_path, 'w')
        energy_file = open(energy_path, 'w')

        calculate_energy_BDF(mass_file, energy_file, pde, time,
                             eta_old, eta_old, q_old, q_old,
                             phi_1_old, phi_2_old, phi_3_old, u_old,
                             phi_1_old, phi_2_old, phi_3_old, u_old
                             )


    # initialization phi 1
    option1 = {'printflag': True,
              'plotflag': False,
              'saveflag': False,
              'energyflag': False,
              'savefinal': False}
    P_time = (dt, t0, t0 + dt, tsave)
    phi_1_now, phi_2_now, phi_3_now, mu_1_now, mu_2_now, mu_3_now, u_now, p_now, eta_now, q_now = \
        ternaryCACNS_2D_solve_DRLM_1st(pde, P_time, phi_function_space, p_function_space,
                                      u_function_space, NS_function_space, option1)
    # eta_now = Constant(eta_now)
    # q_now = Constant(q_now)

    if option['energyflag']:
        # calculate_energy_1st(mass_file, energy_file, pde, time+float(dt), phi_1_now, phi_2_now, phi_3_now, u_now, eta_now,
        #                      q_now)

        calculate_energy_BDF(mass_file, energy_file, pde, time+float(dt),
                             eta_now, eta_old, q_now, q_old,
                             phi_1_now, phi_2_now, phi_3_now, u_now,
                             phi_1_old, phi_2_old, phi_3_old, u_old
                             )

    rhs_phi_1_fun = Function(phi_function_space)
    rhs_phi_2_fun = Function(phi_function_space)
    rhs_phi_3_fun = Function(phi_function_space)

    f_fun = Function(u_function_space)

    # ternaryCAC_weak_form_lhs = (
    #         inner(phi_test, phi_trial) * (3 / (2 * dt)) * dx
    #         + 3 / 4 * pde.M * pde.epsilon ** 2 * inner(grad(phi_test), grad(phi_trial)) * dx
    #         + pde.M * pde.S * inner(phi_test, phi_trial) * dx
    # )

    ternaryCAC_weak_form_lhs = (
            inner(phi_test, phi_trial) * (3 / (2 * dt)) * dx
            + 3 / 4 * pde.M * pde.epsilon ** 2 * inner(grad(phi_test), grad(phi_trial)) * dx
    )

    if float(pde.S) != 0.0:
        ternaryCAC_weak_form_lhs += pde.M * pde.S * inner(phi_test, phi_trial) * dx

    if hasattr(pde, 'compute_rhs'):
        pde.compute_rhs()

        rhs_phi_1_fun.project(pde.rhs_phi_1)
        rhs_phi_2_fun.project(pde.rhs_phi_2)
        rhs_phi_3_fun.project(pde.rhs_phi_3)

        f_fun.project(pde.f)

    f1 = Function(phi_function_space)
    f2 = Function(phi_function_space)
    f3 = Function(phi_function_space)

    u_p_1 = Function(NS_function_space)
    u_p_2 = Function(NS_function_space)

    phi_1_next = Function(phi_function_space)
    phi_2_next = Function(phi_function_space)
    phi_3_next = Function(phi_function_space)
    phi_11_next = Function(phi_function_space)
    phi_12_next = Function(phi_function_space)
    phi_21_next = Function(phi_function_space)
    phi_22_next = Function(phi_function_space)
    phi_31_next = Function(phi_function_space)
    phi_32_next = Function(phi_function_space)
    mu_1_next = Function(phi_function_space)
    mu_2_next = Function(phi_function_space)
    mu_3_next = Function(phi_function_space)

    mesh = phi_function_space.mesh()
    dxm = Measure("dx", domain=mesh)
    Vol = assemble(Constant(1.0) * dxm)

    mean_fb1 = Constant(0.0)  # mean(f1+beta_star)
    mean_fb2 = Constant(0.0)  # mean(f2+beta_star)
    mean_fb3 = Constant(0.0)  # mean(f3+beta_star)

    beta_star = -pde.SigmaT * (f1 / pde.Sigma1 + f2 / pde.Sigma2 + f3 / pde.Sigma3)
    mean_fb1.assign(assemble((f1 + beta_star) * dxm) / Vol)
    mean_fb2.assign(assemble((f2 + beta_star) * dxm) / Vol)
    mean_fb3.assign(assemble((f3 + beta_star) * dxm) / Vol)

    g1_sub1rhs1, g1_sub1rhs2, g1_sub2rhs1, g1_sub2rhs2 = get_rhs_2bdf(
        pde, dt, phi_1_now, phi_1_old, u_now, u_old, f1, pde.Sigma1, beta_star, mean_fb1
    )
    g2_sub1rhs1, g2_sub1rhs2, g2_sub2rhs1, g2_sub2rhs2 = get_rhs_2bdf(
        pde, dt, phi_2_now, phi_2_old, u_now, u_old, f2, pde.Sigma2, beta_star, mean_fb2
    )
    g3_sub1rhs1, g3_sub1rhs2, g3_sub2rhs1, g3_sub2rhs2 = get_rhs_2bdf(
        pde, dt, phi_3_now, phi_3_old, u_now, u_old, f3, pde.Sigma3, beta_star, mean_fb3
    )

    # Right-hand side components
    g1_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g1_sub1rhs1 + g1_sub1rhs2 + rhs_phi_1_fun) * dx
    g1_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g1_sub2rhs1 - g1_sub2rhs2) * dx
    g2_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g2_sub1rhs1 + g2_sub1rhs2 + rhs_phi_2_fun) * dx
    g2_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g2_sub2rhs1 - g2_sub2rhs2) * dx
    g3_ternaryCAC_weak_form_rhs_sub1 = phi_test * (g3_sub1rhs1 + g3_sub1rhs2 + rhs_phi_3_fun) * dx
    g3_ternaryCAC_weak_form_rhs_sub2 = phi_test * (g3_sub2rhs1 - g3_sub2rhs2) * dx

    CAC_problem_g1_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g1_ternaryCAC_weak_form_rhs_sub1,
                                                phi_11_next)
    CAC_problem_g1_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g1_ternaryCAC_weak_form_rhs_sub2,
                                                phi_12_next)
    CAC_problem_g2_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g2_ternaryCAC_weak_form_rhs_sub1,
                                                phi_21_next)
    CAC_problem_g2_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g2_ternaryCAC_weak_form_rhs_sub2,
                                                phi_22_next)
    CAC_problem_g3_1 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g3_ternaryCAC_weak_form_rhs_sub1,
                                                phi_31_next)
    CAC_problem_g3_2 = LinearVariationalProblem(ternaryCAC_weak_form_lhs, g3_ternaryCAC_weak_form_rhs_sub2,
                                                phi_32_next)

    # 1200
    cac_solver_parameters = {
        "ksp_type": "cg",
        "ksp_rtol": 1e-8,
        "ksp_atol": 1e-10,
        "ksp_max_it": 200,
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
    }

    ### space
    # cac_solver_parameters = {
    #     "ksp_type": "cg",
    #     "ksp_rtol": 1e-12,
    #     "ksp_atol": 1e-14,
    #     "ksp_max_it": 1000,
    #     "pc_type": "hypre",
    #     "pc_hypre_type": "boomeramg",
    # }
    CAC_solver_g1_1 = LinearVariationalSolver(CAC_problem_g1_1,solver_parameters=cac_solver_parameters)
    CAC_solver_g1_2 = LinearVariationalSolver(CAC_problem_g1_2,solver_parameters=cac_solver_parameters)
    CAC_solver_g2_1 = LinearVariationalSolver(CAC_problem_g2_1,solver_parameters=cac_solver_parameters)
    CAC_solver_g2_2 = LinearVariationalSolver(CAC_problem_g2_2,solver_parameters=cac_solver_parameters)
    CAC_solver_g3_1 = LinearVariationalSolver(CAC_problem_g3_1,solver_parameters=cac_solver_parameters)
    CAC_solver_g3_2 = LinearVariationalSolver(CAC_problem_g3_2,solver_parameters=cac_solver_parameters)

    # CAC_solver_g1_1 = LinearVariationalSolver(CAC_problem_g1_1)
    # CAC_solver_g1_2 = LinearVariationalSolver(CAC_problem_g1_2)
    # CAC_solver_g2_1 = LinearVariationalSolver(CAC_problem_g2_1)
    # CAC_solver_g2_2 = LinearVariationalSolver(CAC_problem_g2_2)
    # CAC_solver_g3_1 = LinearVariationalSolver(CAC_problem_g3_1)
    # CAC_solver_g3_2 = LinearVariationalSolver(CAC_problem_g3_2)

    u_trial, p_trial = TrialFunctions(NS_function_space)  # Trial functions
    u_test, p_test = TestFunctions(NS_function_space)  # Test functions

    ns_utemp_lhs = (3 / (2 * dt) * inner(u_trial, u_test) * dx + 1 / pde.Re * inner(grad(u_trial), grad(u_test)) * dx)\
                   - inner(p_trial, div(u_test)) * dx + inner(div(u_trial), p_test) * dx
    nullspace = MixedVectorSpaceBasis(NS_function_space, [NS_function_space.sub(0), VectorSpaceBasis(constant=True)])

    case_name = getattr(pde, 'case_name', 'default')

    if case_name == 'ex08':
        ns_u1_rhs = inner((4 * u_now - u_old) / (2 * dt) + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx\
                    + inner(pde.g * phi_3_next, u_test) * dx
    # elif case_name == 'ex09':
    #     rho_mix = pde.rho1 * phi_1_next + pde.rho2 * phi_2_next + pde.rho3 * phi_3_next
    #     buoyancy = (rho_mix - pde.rho_c) * pde.g
    #
    #     ns_u1_rhs = inner((4 * u_now - u_old) / (2 * dt) + f_fun, u_test) * dx \
    #                 - eta_next * inner(phi_1_next * grad(mu_1_next)
    #                                    + phi_2_next * grad(mu_2_next)
    #                                    + phi_3_next * grad(mu_3_next), u_test) * dx\
    #                 + inner(buoyancy, u_test) * dx
    elif case_name in ['ex07', 'ex09']:
        rho_mix = (
                pde.rho1 * phi_1_next
                + pde.rho2 * phi_2_next
                + pde.rho3 * phi_3_next
        )

        buoyancy = (rho_mix - pde.rho_star) * pde.g
        # cap_scale = Constant(1)
        # ns_u1_rhs = inner((4 * u_now - u_old) / (2 * dt), u_test) * dx \
        #             - cap_scale * eta_next * inner(
        #     phi_1_next * grad(mu_1_next)
        #     + phi_2_next * grad(mu_2_next)
        #     + phi_3_next * grad(mu_3_next),
        #     u_test
        # ) * dx
        ns_u1_rhs = inner((4 * u_now - u_old) / (2 * dt) + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx \
                    + inner(buoyancy, u_test) * dx
    else:
        ns_u1_rhs = inner((4 * u_now - u_old) / (2 * dt) + f_fun, u_test) * dx \
                    - eta_next * inner(phi_1_next * grad(mu_1_next)
                                       + phi_2_next * grad(mu_2_next)
                                       + phi_3_next * grad(mu_3_next), u_test) * dx
    ns_u2_rhs = inner(- dot((2 * u_now - u_old), nabla_grad(2 * u_now - u_old)), u_test) * dx

    dim = NS_function_space.mesh().geometric_dimension()
    zero_vec = Constant((0.0,) * dim)

    bcs = DirichletBC(NS_function_space.sub(0), zero_vec, "on_boundary")

    if hasattr(pde, 'compute_rhs'):
        # 精确解边界条件
        bcs_u = DirichletBC(NS_function_space.sub(0), pde.u_exact, "on_boundary")
    # elif case_name == 'ex05':
    #     bc_u_bottom = DirichletBC(
    #         NS_function_space.sub(0).sub(0),
    #         Constant(0.0), 1
    #     )
    #     bc_v_bottom = DirichletBC(
    #         NS_function_space.sub(0).sub(1),
    #         Constant(0.0), 1
    #     )
    #     bc_u_top = DirichletBC(
    #         NS_function_space.sub(0).sub(0),
    #         Constant(0.0), 2
    #     )
    #     bc_v_top = DirichletBC(
    #         NS_function_space.sub(0).sub(1),
    #         Constant(0.0), 2
    #     )
    #     bcs_u = [bc_u_bottom, bc_v_bottom, bc_u_top, bc_v_top]
    #     bcs = bcs_u

    elif case_name == 'ex06':
        # 剪切流：上下边界给定水平速度，竖直速度为 0
        bc_u_bottom = DirichletBC(
            NS_function_space.sub(0).sub(0), pde.u_bottom_val, 1
        )
        bc_u_top = DirichletBC(
            NS_function_space.sub(0).sub(0), pde.u_top_val, 2
        )

        bc_v_bottom = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 1
        )
        bc_v_top = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 2
        )

        bcs_u = [bc_u_bottom, bc_u_top, bc_v_bottom, bc_v_top]
        bcs = bcs_u
    elif case_name == 'ex07':
        # KHI: x-direction is periodic.
        # Only impose no-slip boundary condition on bottom and top boundaries.

        bc_u_bottom = DirichletBC(
            NS_function_space.sub(0).sub(0), Constant(0.0), 1
        )
        bc_v_bottom = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 1
        )

        bc_u_top = DirichletBC(
            NS_function_space.sub(0).sub(0), Constant(0.0), 2
        )
        bc_v_top = DirichletBC(
            NS_function_space.sub(0).sub(1), Constant(0.0), 2
        )

        bcs_u = [bc_u_bottom, bc_v_bottom, bc_u_top, bc_v_top]
        bcs = bcs_u

    else:
        # 全边界零速度
        bcs_u = DirichletBC(NS_function_space.sub(0), zero_vec, "on_boundary")

    ns_up_1 = LinearVariationalProblem(ns_utemp_lhs, ns_u1_rhs, u_p_1,bcs=bcs_u)
    ns_up_2 = LinearVariationalProblem(ns_utemp_lhs, ns_u2_rhs, u_p_2,bcs=bcs)

    ns_solver_parameters = {
        "snes_type": "ksponly",
        "mat_type": "aij",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    ns_up_1_solver = LinearVariationalSolver(ns_up_1, solver_parameters=ns_solver_parameters, nullspace=nullspace)
    ns_up_2_solver = LinearVariationalSolver(ns_up_2, solver_parameters=ns_solver_parameters, nullspace=nullspace)
    # ns_up_1_solver = LinearVariationalSolver(ns_up_1, nullspace=nullspace)
    # ns_up_2_solver = LinearVariationalSolver(ns_up_2, nullspace=nullspace)

    u1, p1 = u_p_1.subfunctions
    u2, p2 = u_p_2.subfunctions

    for nt in trange(1, nplots):
        # print(nt)
        phi_1_star = 2 * phi_1_now - phi_1_old
        phi_2_star = 2 * phi_2_now - phi_2_old
        phi_3_star = 2 * phi_3_now - phi_3_old

        u_star = 2 * u_now - u_old

        fun_f(pde, phi_1_star, phi_2_star, phi_3_star, f1, f2, f3)

        time = float(t0 + (nt + 1) * dt)
        pde.t.assign(time)  # Update time in exact solution

        if hasattr(pde, 'compute_rhs'):
            pde.compute_rhs()

            # 把 UFL 表达式投影/插值到 Function 容器里（确保 form 看到更新）
            rhs_phi_1_fun.project(pde.rhs_phi_1)
            rhs_phi_2_fun.project(pde.rhs_phi_2)
            rhs_phi_3_fun.project(pde.rhs_phi_3)

            f_fun.project(pde.f)

        beta_star = -pde.SigmaT * (f1 / pde.Sigma1 + f2 / pde.Sigma2 + f3 / pde.Sigma3)
        mean_fb1.assign(assemble((f1 + beta_star) * dxm) / Vol)
        mean_fb2.assign(assemble((f2 + beta_star) * dxm) / Vol)
        mean_fb3.assign(assemble((f3 + beta_star) * dxm) / Vol)

        g1_sub1rhs1, g1_sub1rhs2, g1_sub2rhs1, g1_sub2rhs2 = get_rhs_2bdf(
            pde, dt, phi_1_now, phi_1_old, u_now, u_old, f1, pde.Sigma1, beta_star, mean_fb1
        )
        g2_sub1rhs1, g2_sub1rhs2, g2_sub2rhs1, g2_sub2rhs2 = get_rhs_2bdf(
            pde, dt, phi_2_now, phi_2_old, u_now, u_old, f2, pde.Sigma2, beta_star, mean_fb2
        )
        g3_sub1rhs1, g3_sub1rhs2, g3_sub2rhs1, g3_sub2rhs2 = get_rhs_2bdf(
            pde, dt, phi_3_now, phi_3_old, u_now, u_old, f3, pde.Sigma3, beta_star, mean_fb3
        )

        CAC_solver_g1_1.solve()
        CAC_solver_g1_2.solve()
        CAC_solver_g2_1.solve()
        CAC_solver_g2_2.solve()
        CAC_solver_g3_1.solve()
        CAC_solver_g3_2.solve()

        eta_initial_guess = 1.0

        eta_next_val = newton(
            lambda eta_from_scipy: fun_solve_eta_2bdf(eta_from_scipy,
                                                      pde, eta_now, eta_old, theta_eta,
                                                      phi_11_next, phi_12_next, phi_21_next, phi_22_next, phi_31_next,
                                                      phi_32_next,
                                                      phi_1_star, phi_2_star, phi_3_star,
                                                      phi_1_now, phi_2_now, phi_3_now, phi_1_old, phi_2_old, phi_3_old,
                                                      Fun, fun_1, fun_2, fun_3
                                                      ),
            eta_initial_guess
        )

        eta_next.assign(float(eta_next_val))

        # Update solutions
        phi_1_next.assign(phi_11_next + eta_next * phi_12_next)
        phi_2_next.assign(phi_21_next + eta_next * phi_22_next)
        phi_3_next.assign(phi_31_next + eta_next * phi_32_next)

        # 直接算mu
        mu_1_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma1 * div(grad(phi_1_next))
                + 12 * eta_next * (f1 + beta_star)
                + pde.S * pde.Sigma1 * (phi_1_next - phi_1_star)
        )
        mu_2_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma2 * div(grad(phi_2_next))
                + 12 * eta_next * (f2 + beta_star)
                + pde.S * pde.Sigma2 * (phi_2_next - phi_2_star)
        )
        mu_3_expr = (
                - 3 / 4 * pde.epsilon ** 2 * pde.Sigma3 * div(grad(phi_3_next))
                + 12 * eta_next * (f3 + beta_star)
                + pde.S * pde.Sigma3 * (phi_3_next - phi_3_star)
        )

        mu_1_next.project(mu_1_expr)
        mu_2_next.project(mu_2_expr)
        mu_3_next.project(mu_3_expr)

        ns_up_1_solver.solve()
        ns_up_2_solver.solve()

        # dxm = Measure("dx", domain=mesh)
        # Vol = assemble(Constant(1.0) * dxm)
        #
        # # p1去均值
        # mean_p1 = assemble(p1 * dxm) / Vol
        # p1.assign(p1 - mean_p1)
        #
        # mean_p2 = assemble(p2 * dxm) / Vol
        # p2.assign(p2 - mean_p2)

        A, B, C = fun_solve_q_2bdf(q_now, q_old, theta_q, eta_next, dt, pde.Re, phi_1_next, phi_2_next, phi_3_next,
                                   phi_1_star,
                                   phi_2_star, phi_3_star, mu_1_next, mu_2_next, mu_3_next, u1, u2, u_star, u_now,
                                   u_old)

        discriminant = B ** 2 - 4 * A * C
        if discriminant < 0:
            error('判别式小于零，方程无实数解！')

        disc = sqrt(discriminant)

        if B >= 0:
            qtmp = -0.5 * (B + disc)
        else:
            qtmp = -0.5 * (B - disc)

        q_sol1 = qtmp / A
        q_sol2 = C / qtmp

        if abs(q_sol1 - 1.0) <= abs(q_sol2 - 1.0):
            q = q_sol1
        else:
            q = q_sol2

        q_next.assign(float(q))
        # q_next = Constant(1.0)

        # u_next.interpolate(u1 + q_next * u2)
        # p_next.interpolate(p1 + q_next * p2)
        u_next.project(u1 + q_next * u2)
        p_next.project(p1 + q_next * p2)

        u_old.assign(u_now)
        p_old.assign(p_now)
        phi_1_old.assign(phi_1_now)
        phi_2_old.assign(phi_2_now)
        phi_3_old.assign(phi_3_now)
        mu_1_old.assign(mu_1_now)
        mu_2_old.assign(mu_2_now)
        mu_3_old.assign(mu_3_now)
        eta_old.assign(eta_now)
        q_old.assign(q_now)

        u_now.assign(u_next)
        p_now.assign(p_next)

        # Prepare for next iteration
        phi_1_now.assign(phi_1_next)
        phi_2_now.assign(phi_2_next)
        phi_3_now.assign(phi_3_next)
        mu_1_now.assign(mu_1_next)
        mu_2_now.assign(mu_2_next)
        mu_3_now.assign(mu_3_next)
        eta_now.assign(eta_next)
        q_now.assign(q_next)

        if option['energyflag']:
            calculate_energy_BDF(mass_file, energy_file, pde, time,
                                 eta_now, eta_old, q_now, q_old,
                                 phi_1_now, phi_2_now, phi_3_now, u_now,
                                 phi_1_old, phi_2_old, phi_3_old, u_old,
                                 )

        # Save and output
        if 0 == (nt + 1) % nsave:
            if option['printflag']:
                print(
                    f't={time:.4f}/{float(final):.3f}, dt={float(dt):.4e}, eta={float(eta_now):6f}, q={float(q_now):6f}')

            if option['saveflag']:
                phi_1_out.assign(phi_1_next)
                phi_2_out.assign(phi_2_next)
                phi_3_out.assign(phi_3_next)
                u_out.assign(u_next)

                vtk_phi1.write(phi_1_out, time=time)
                vtk_phi2.write(phi_2_out, time=time)
                vtk_phi3.write(phi_3_out, time=time)
                vtk_u.write(u_out, time=time)

    # Final data saving
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        if option['savefinal']:
            name = f'phi_epsilon{pde.epsilon}_M{pde.M}_dt{float(dt)}'
            if not os.path.exists(pathError):
                os.makedirs(pathError)

    if option['energyflag']:
        mass_file.close()
        energy_file.close()

    return phi_1_next, phi_2_next, phi_3_next, mu_1_next, mu_2_next, mu_3_next, u_next, p_next, eta_next, q_next
