import numpy as np
from scipy.optimize import minimize
from get_neighbour_indices import neighbour_indices
from inverse_model import unpack_parameters, cost_func, cutoff_func
from find_category import estimate_n_categories, optimize_categories

def read_spin_config(filename, dtype=int):
    """
    Reads file based on file name and returns:
        Values = Spin configuration for every sample.
        M = number of samples,
        N = Number of grid points.
    """
    with open(filename, "r") as file:
        data = file.read()

    values = []
    assa = data.split("][")
    for a in assa:
        b = np.array(a.replace("[", " ").replace("]"," ").split(), dtype = dtype)
        values.append(b)
    values = np.array(values)

    M, N = values.shape
    return values, M, N

def main():
    # -----------------------------
    # 0. Define input file and parameters
    # -----------------------------
    input_file ='spin_config_cata_8.txt'
    neighbour_level = None
    periodic_BC = True
    n_h = 1
    n_expected_categories = 2
    
    # Regularization for coupling and bias + delta cutoff 
    lambda_J = 1e-5
    lambda_h = 1e-5
    cutoff_delta = 1e-3

    # -----------------------------
    # 1.1. Read Input file and get neighbourhood indices
    # -----------------------------
    # file_path = "C:/Users/oscar/Desktop/UppsalaUniversitet/ProjectCourseHT26/"
    file_path = "C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/"
    spin, M, N = read_spin_config(file_path + input_file)
    neighbours = neighbour_indices(N, level=neighbour_level, periodic_bc=periodic_BC)
    print(M, '   ', N)
    
    # -----------------------------
    # 1.2. get number of optimization variables
    # -----------------------------
    n_J = len(neighbours)
    theta0 = np.zeros(n_h + n_J*(n_J -1)//2)
    
    # -----------------------------
    # 2. Run optimization of PLD  with L-BFGS and use cutoff_delta on the optimized parameters
    # -----------------------------
    results = minimize(cost_func, theta0, args=(n_h, N, spin, neighbours, lambda_J, lambda_h),
                        jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-10})
    J_est, h_est = unpack_parameters(results.x, N, n_h, neighbours)
    J_delta, neighbours = cutoff_func(J_est, neighbours, delta = cutoff_delta)

    # ------------------------------------------
    # 3. Call category functions. 
    #   .1    Estimate n_categories to check if expected n_categories is reasonable.
    #   .2    Optimize categories from coupling matrix.  
    # ------------------------------------------
    K = estimate_n_categories(J_delta, max_categories=10)
    
    if K != n_expected_categories:
        print(f'We have different expected to estimated categories.\n{n_expected_categories} expected and {K} estimated.')
    best_categories, best_J_category, best_error, J_fitted = optimize_categories(N=N, J=J_delta, n_categories=n_expected_categories, neighbourhood=neighbours)
    
    
    # ------------------------------------------
    # 4. Export and show results.
    # ------------------------------------------


if __name__ == "__main__":
    main()