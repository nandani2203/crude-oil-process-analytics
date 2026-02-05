import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import os

PLOTS_PATH = "results/plots/"


# -----------------------------
# Reaction Rate Matrix
# -----------------------------
def reaction_matrix():

    K = np.array([
        [-0.3148, 0],
        [0.2787, -0.0101]
    ])

    return K


# -----------------------------
# SVD Analysis
# -----------------------------
def compute_svd(K):

    U, S, Vt = np.linalg.svd(K)

    sigma_max = S[0]
    sigma_min = S[-1]

    epsilon = sigma_min / sigma_max

    print("Singular Values:", S)
    print("Time-scale separation (ε):", epsilon)

    return U, S, Vt


# -----------------------------
# Reaction Kinetics ODE System
# -----------------------------
def kinetics_ode(t, C, k1, k2, k3):

    CR, CL = C

    dCR_dt = -(k1 + k2) * CR
    dCL_dt = k1 * CR - k3 * CL

    return [dCR_dt, dCL_dt]


# -----------------------------
# Simulation
# -----------------------------
def simulate_kinetics():

    k1 = 0.2787
    k2 = 0.0361
    k3 = 0.0101

    t_span = (0.1, 100)
    t_eval = np.logspace(-1, 2, 200)

    sol = solve_ivp(
        kinetics_ode,
        t_span,
        [1.0, 0.0],
        t_eval=t_eval,
        args=(k1, k2, k3)
    )

    return sol


# -----------------------------
# Plot Concentration vs Time
# -----------------------------
def plot_concentration(sol):

    os.makedirs(PLOTS_PATH, exist_ok=True)

    plt.figure(figsize=(10,6))
    plt.xscale("log")

    plt.plot(sol.t, sol.y[0], label="Residue (CR)")
    plt.plot(sol.t, sol.y[1], label="Liquid (CL)")

    plt.xlabel("Time")
    plt.ylabel("Concentration")
    plt.title("Hydrocracking Kinetics")
    plt.legend()

    plt.savefig(PLOTS_PATH + "concentration_vs_time.png")
    plt.close()


# -----------------------------
# Phase Portrait
# -----------------------------
def plot_phase_portrait():

    k1 = 0.2787
    k2 = 0.0361
    k3 = 0.0101

    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 200)

    initial_conditions = [1.0, 0.5, 0.25]

    os.makedirs(PLOTS_PATH, exist_ok=True)

    plt.figure(figsize=(8,6))

    for CR0 in initial_conditions:

        sol = solve_ivp(
            kinetics_ode,
            t_span,
            [CR0, 0],
            args=(k1, k2, k3),
            t_eval=t_eval
        )

        plt.plot(sol.y[0], sol.y[1], label=f"CR0 = {CR0}")

    plt.xlabel("Residue Concentration (CR)")
    plt.ylabel("Liquid Concentration (CL)")
    plt.title("Phase Portrait — Hydrocracking Kinetics")
    plt.legend()

    plt.savefig(PLOTS_PATH + "phase_portrait.png")
    plt.close()


# -----------------------------
# Main Runner
# -----------------------------
if __name__ == "__main__":

    print("Running Hydrocracking Kinetics Module...")

    K = reaction_matrix()

    compute_svd(K)

    sol = simulate_kinetics()

    plot_concentration(sol)

    plot_phase_portrait()

    print("Kinetics Simulation Completed Successfully")
