
import numpy as np
import ast
from scipy.optimize import minimize
from scipy.special import expit
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. EMPIRICAL OBSERVABLES
# --------------------------------------------------

def avg_mag(spin):
    """
    Average magnetization of every spin.

    spin: (M, N)
    Returns: (N,)
    """
    return np.mean(spin, axis=0)


def avg_C(spin):
    """
    Average pairwise spin correlations.

    spin: (M, N)
    Returns: (N, N)
    """
    M, N = spin.shape

    C_tot = np.zeros((N, N))

    for mu in range(M):
        sspin = spin[mu]

        for i in range(N):
            for j in range(i + 1, N):
                C_tot[i, j] += sspin[i] * sspin[j]
                C_tot[j, i] += sspin[i] * sspin[j]

    return C_tot / M


# --------------------------------------------------
# 2. READ SPIN CONFIGURATIONS
# --------------------------------------------------

def read_spin_config(filename):

    with open(filename, "r") as file:
        data = file.read()

    values = []
    assa = data.split("][")
    for a in assa:
        b = np.array(a.replace("[", " ").replace("]"," ").split(), dtype=int)
        values.append(b)

    values = np.array(values)

    # values = np.array(values, dtype=int)
    M, N = values.shape

    print(M, '   ', N)
    # spin = values.reshape(M, L*L)

    return values, M, N


# --------------------------------------------------
# 3. CONVERT PARAMETERS INTO J AND h
# --------------------------------------------------

def unpack_parameters(theta, N):

    n_J = N * (N - 1) // 2

    h = theta[:N]

    J = np.zeros((N, N))

    # Extract upper triangular coupling parameters.
    indices = np.triu_indices(N, k=1)

    J[indices] = theta[N:N + n_J]

    # Coupling matrix must be symmetric.
    J += J.T

    return J, h


# --------------------------------------------------
# 4. PSEUDOLIKELIHOOD COST FUNCTION
# --------------------------------------------------

def cost_func(theta, spin, L, lambda_J, lambda_h):

    M, N = spin.shape

    J, h = unpack_parameters(theta, N)

    # Local effective field acting on each spin.
    local_field = spin @ J + h

    # Negative log pseudolikelihood.
    z = 2 * spin * local_field

    loss = np.sum(np.logaddexp(0, -z)) / (M * N)

    # L2 regularization.
    indices = np.triu_indices(N, k=1)

    # reg_J = 0.5 * lambda_J * np.sum(J[indices]**2)
    # reg_h = 0.5 * lambda_h * np.sum(h**2)
    reg_J = 0.5 * lambda_J * np.sum(J[indices])
    reg_h = 0.5 * lambda_h * np.sum(h)

    loss += reg_J + reg_h

    # ----------------------------------------------
    # Analytical gradients
    # ----------------------------------------------

    d = -2 * spin * expit(-z) / (M * N)

    # Magnetic field gradient.
    grad_h = np.sum(d, axis=0) + lambda_h * h

    if 1==0:
        # H1 regularization on fields
        h_grid = h.reshape(L, L)

        # Periodic nearest-neighbour differences
        diff_x = h_grid - np.roll(h_grid, 1, axis=0)
        diff_y = h_grid - np.roll(h_grid, 1, axis=1)

        reg_h = 0.5 * lambda_h * (
            np.sum(diff_x**2) + np.sum(diff_y**2)
        )

        loss += reg_h

        # Gradient of the H1 penalty
        grad_h_grid = lambda_h * (
            4 * h_grid
            - np.roll(h_grid, 1, axis=0)
            - np.roll(h_grid, -1, axis=0)
            - np.roll(h_grid, 1, axis=1)
            - np.roll(h_grid, -1, axis=1)
        )

        grad_h += grad_h_grid.ravel()

    # Coupling gradient.
    grad_J = d.T @ spin
    grad_J += grad_J.T

    grad_J += lambda_J * J

    # Extract independent coupling parameters.
    grad_couplings = grad_J[indices]

    gradient = np.concatenate((grad_h, grad_couplings))

    return loss, gradient

# --------------------------------------------------
# 6. estimate catagories
# --------------------------------------------------

def estimate_catagories(J, N, L):
    J_matrix = np.zeros(2,2)
    J_prim = np.zeros(2,N)
    catagories = np.zeros(N)

    ## Get coupling strengths of each row:
    index = 0 
    for row in J:
        mean = np.sum(row)/(N-1)
        count0 = 0
        count1 = 0
        for value in row:
            if value > mean:
                J_prim[index,0] += value
                count0 +=1
            else:
                J_prim[index,1] += value
                count1 +=1
        J_prim[index, 0] /= count0
        J_prim[index, 1] /= count1
        index +=1


    ## set in function and use recursive condition for tolerance.
    def _help(categories, tol):
        if tol > 1e1:
            return categories, -1
        for index in range(N):
            # if J_prim[index, 0] == J_prim[index+1, 0] and J_prim[index, 1] != J_prim[index+1, 1]:
            #     catagories[index] = 1
            # elif J_prim[index, 0] == J_prim[index+1, 1] and J_prim[index, 1] != J_prim[index+1, 0]:
            #     catagories[index] = 1
            # else:
            #     continue
            if np.isclose(J_prim[index, 0], J_prim[index+1, 0], rtol=tol) and not np.isclose(J_prim[index, 1], J_prim[index+1, 1], rtol=tol):
                catagories[index] = 1
            elif np.isclose(J_prim[index, 0], J_prim[index+1, 1], rtol=tol) and np.isclose(J_prim[index, 1], J_prim[index+1, 0], rtol=tol):
                catagories[index] = 1
            else:
                continue

        if np.sum(catagories)%2 != 0:
            tol *= 2
            categories, tol =_help(categories, tol)
        return categories, tol
    tol = 1e-1
    categories, tol = _help(categories, tol)
    ## stop recursive
    if tol == -1:
        print("no groups found within acceptable tolerance")
        raise(ValueError)
    categories = np.reshape(categories, L)

    ## Calc J_matrix from categories.
    def _hjelp(J_matrix):
        count0 = 0
        count1 = 0
        for i in range(N):
            if categories[i] == 1:
                J_matrix[0,:] += J_prim[i]
                count0 +=1
            else:
                J_matrix[1,:] += J_prim[i]
                count1 +=1
        J_matrix[0,:] /= count0
        J_matrix[1,:] /= count1
        if np.isclose(J_matrix[0, 0], J_matrix[1, 0], rtol=tol):
            var = J_matrix[1, 0]
            J_matrix[1, 0] = J_matrix[1,1]
            J_matrix[1, 1] = var
        elif np.isclose(J_matrix[0, 1], J_matrix[1, 1], rtol=tol):
            var = J_matrix[0, 0]
            J_matrix[0, 0] = J_matrix[0,1]
            J_matrix[0, 1] = var
        elif np.isclose(J_matrix[0, 0], J_matrix[1, 1], rtol=tol):
            var = J_matrix[:, 0]
            J_matrix[:, 0] = J_matrix[:, 1]
            J_matrix[:, 1] = var            
        return J_matrix
    J_matrix = _hjelp(J_matrix)
    return categories, tol, J_matrix

# --------------------------------------------------
# 5. MAIN
# --------------------------------------------------

def main():

    # Lattice dimensions.

    # Read configurations.
    spin, M, N = read_spin_config("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/spin_config_cata_8.txt")

    L = int(N**0.5)
    print("Number of configurations:", M)
    print("Number of spins:", N)

    # Calculate empirical observables.
    m_obs = avg_mag(spin)
    C_obs = avg_C(spin)

    # print("Average magnetization:")
    # print(m_obs)

    # print("Average correlation matrix:")
    # print(C_obs)

    # Number of unknown parameters.
    n_params = N + N * (N - 1) // 2

    # Initial guess for all parameters.
    theta0 = np.zeros(n_params)

    lambda_J = 1e-5
    lambda_h = 1e-5

    # Optimize pseudolikelihood.
    results = minimize(
        cost_func,
        theta0,
        args=(spin, L, lambda_J, lambda_h),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": 2000,
            "ftol": 1e-10
        }
    )

    # Extract estimated parameters.
    J_est, h_est = unpack_parameters(results.x, N)

    # =========================================== #
    #         TO DO: Chatagorize J_est.           #
    # =========================================== #

    #A = estimate_catagories()

    # print("\nOptimization successful:", results.success)
    # print("Optimization message:", results.message)
    # print("Final cost:", results.fun)

    # print("\nEstimated magnetic fields:")
    # print(h_est)

    # print("\nEstimated coupling matrix:")
    # print(J_est)

    choose_spin = 10
    J_local = J_est[choose_spin, :].reshape(L, L)

    print(f"\nInteractions of spin {choose_spin} with all other spins:")
    print(np.round(J_local, 4))

    print("Fraction of positive spins:", np.mean(spin == 1))
    print("Fraction of negative spins:", np.mean(spin == -1))
    print(np.sum(spin)/M)

    plt.plot(h_est)
    plt.figure()
    plt.pcolormesh(range(N), range(N), J_est, shading='auto')
    plt.colorbar()
    plt.show()


    return J_est, h_est, results


if __name__ == "__main__":
    J_est, h_est, results = main()
