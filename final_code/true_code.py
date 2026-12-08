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
    file_path = "C:/Users/oscar/Desktop/UppsalaUniversitet/ProjectCourseHT26/"
    spin, M, N = read_spin_config(file_path + 'spin_config_cata_8.txt')
    print(M, '   ', N)
    neighbours = neighbour_indices(N, level=None, periodic_bc=True)
    n_J = len(neighbours)
    n_h = 1
    theta0 = np.zeros(n_h + n_J*(n_J -1)//2)
    
    lambda_J = 1e-5
    lambda_h = 1e-5

    results = minimize(cost_func, theta0, args=(n_h, N, spin, neighbours, lambda_J, lambda_h),
                        jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-10})
    
    J_est, h_est = unpack_parameters(results.x, N, n_h, neighbours)

    # ------------------------------------------
    # ADD cutoff value (\delta) to J_est
    # ------------------------------------------
    J_delta, neighbours = cutoff_func(J_est, neighbours, delta = 1e-3)

    # ------------------------------------------
    # Call category function. Input: Neighbours or level?
    # ------------------------------------------
    K = estimate_n_categories(J_delta, max_categories=10)
    n_categories = 2
    if K != n_categories:
        print(f'We have different expected to estimated categories.\n{n_categories} expected and {K} estimated.')
    best_categories, best_J_category, best_error, J_fitted = optimize_categories(N, J_delta, n_categories=2, neighbourhood=neighbours)

if __name__ == "__main__":
    main()