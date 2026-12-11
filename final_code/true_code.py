import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm#, ListedColormap, BoundaryNorm 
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
    # def fix(values, M, N):
    #     return values.reshape(M,N)
    # M, N = 4000, 24*24
    # values = fix(values, 4000, 24*24)
    return values, M, N


def main(var2):
    # -----------------------------
    # 0. Define input file and parameters
    # -----------------------------
    input_file ='spin_config_8.txt'
    neighbour_level = var2#1                         ## 1, 2, 3, 4, 5 or None
    periodic_BC = True                          ## True or False
    n_h = 1                                     ## 0, 1 or 2 (for no bias, constant bias, invividual bias))
    n_expected_categories = 2                   ## Between 1 and N. 
    
    # Regularization for coupling and bias + delta cutoff 
    lambda_J = 1e-5
    lambda_h = 1e-4
    cutoff_delta = 5e-4

    # -----------------------------
    # 1.1. Read Input file and get neighbourhood indices
    # -----------------------------
    # file_path = "C:/Users/oscar/Desktop/UppsalaUniversitet/ProjectCourseHT26/"
    file_path = "C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/Data/"
    spin, M, N = read_spin_config(file_path + input_file)
    neighbours = neighbour_indices(N, level=neighbour_level, periodic_bc=periodic_BC)
    print(f'The data has {M} configurations and {N} spins')

    if not n_h:
        M *=2
        spin = np.concatenate(spin, -spin, axis=0)
    
    # -----------------------------
    # 1.2. get number of optimization variables
    # -----------------------------
    if n_h == 2:
        n_h = N
    n_J = len(neighbours)
    theta0 = np.zeros(n_h + n_J)
    
    # -----------------------------
    # 2. Run optimization of PLD  with L-BFGS and use cutoff_delta on the optimized parameters
    # -----------------------------
    results = minimize(cost_func, theta0, args=(n_h, N, spin, neighbours, lambda_J, lambda_h),
                        jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-10})
    J_est, h_est = unpack_parameters(results.x, N, n_h, neighbours)
    J_delta, neighbours = cutoff_func(J_est, neighbours, delta = cutoff_delta)
    print('Estimated coupling matrix J is finished')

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

    # # Exort: J_est, best_categories, best_J_category, 
    # file_place = "C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/Results/"
    # Extra_text = '_N'+str(N)+ '_C'+str(n_expected_categories)+'_lv'+str(level)
    # np.savetxt(file_place + "Best_Categoris" + Extra_text +".txt", best_categories, fmt="%d")
    # np.savetxt(file_place + "Optimized_Coupling_Matrix_"+ Extra_text +".txt", J_est, fmt="%f")
    # np.savetxt(file_place + "Coupling_Category_matrix_"+ Extra_text +".txt", best_J_category, fmt="%f")
    # np.savetxt(file_place + "Coupling_Fitted_Category_matrix_"+ Extra_text +".txt", J_fitted, fmt="%f")

    # print: best_categories, best_J_category, best_error, h_est (if n_h=1).
    L = int(np.sqrt(N))
    if n_h: 
        print(f'The constant bias field had value: {h_est}')
    print(f'Best error was: {best_error}.')
    print(f'Our best category matrix was:\n{best_categories}.')
    print(f'Our best category matrix was:\n{best_categories.reshape(L,L)}.')
    print(f'Out best category coupling matrix was:\n{best_J_category}.')

    # Plots # Plot: J_est, J_fitted, h_est (if n_h=0).
    if not n_h:
        plt.figure()
        plt.plot(h_est)

    fontsize = 19

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    limit = np.max(abs(J_est))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    # First plot: J_est
    im1 = ax[0].pcolormesh(range(N), range(N), J_est, shading='auto', cmap='bwr', norm=norm)
    cbar1 = fig.colorbar(im1, ax=ax[0], label="Coupling strength")
    cbar1.ax.tick_params(labelsize=fontsize-1)
    cbar1.ax.yaxis.label.set_size(fontsize-1)


    ax[0].set_title(r'$J_{\mathrm{optimized}}$', fontsize=fontsize+1)
    ax[0].set_xlabel('spin index', fontsize=fontsize+1)
    ax[0].set_ylabel('spin index', fontsize=fontsize+1)
    ax[0].tick_params(labelsize=fontsize-1)

    limit = np.max(abs(J_fitted))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    # Second plot: J_fitted
    im2 = ax[1].pcolormesh(range(N), range(N), J_fitted, shading='auto', cmap='bwr', norm=norm)
    cbar2 = fig.colorbar(im2, ax=ax[1], label="Coupling strength")
    cbar2.ax.tick_params(labelsize=fontsize-1)
    cbar2.ax.yaxis.label.set_size(fontsize-1)
    
    

    ax[1].set_title(r'$J_{\mathrm{fitted}}$', fontsize=fontsize+1)
    ax[1].set_xlabel('spin index', fontsize=fontsize+1)
    ax[1].set_ylabel('spin index', fontsize=fontsize+1)
    ax[1].tick_params(labelsize=fontsize)

    # Overall figure title
    fig.suptitle('Optimized and category fitted coupling matrices', fontsize=fontsize+2)

    plt.tight_layout(w_pad=5)
    plt.show()


if __name__ == "__main__":
    # main()
    print('our chosen file is: spin_config_8.txt')
    for level in [None]:#[1, 2, 3, 4, 5, None]:
        print(f'level is: {level}')    
        main(level)


# Results for 2 categories, level 2, Coupling +2 within, -1 outside
# [0 1 0 0 1 0 1 1 0 1 0 0 1 1 1 0 0 1 0 0 1 1 0 0 0 0 0 1 1 0 1 0 0 0 1 1 1 0 1 1 1 0 1 1 1 0 0 0 1 1 1 0 1 0 1 1 1 0 0 0 0 1 1 1] level 1
# [0 0 0 1 1 1 1 0 1 1 1 0 0 1 0 0 0 0 0 1 1 0 0 1 1 0 1 1 0 0 0 0 0 1 1 0 1 1 1 0 0 0 0 1 0 0 1 0 1 0 1 1 1 1 1 0 0 0 1 0 1 1 0 1] level 2
# [0 0 0 1 1 1 1 0 1 1 1 0 0 1 0 0 0 0 0 1 1 0 0 1 1 0 1 1 0 0 0 0 0 1 1 0 1 1 1 0 0 0 0 1 0 0 1 0 1 0 1 1 1 1 1 0 0 0 1 0 1 1 0 1] level 5
# [0 0 0 1 1 1 1 0 1 1 1 0 0 1 0 0 0 0 0 1 1 0 0 1 1 0 1 1 0 0 0 0 0 1 1 0 1 1 1 0 0 0 0 1 0 0 1 0 1 0 1 1 1 1 1 0 0 0 1 0 1 1 0 1] level None

# [0 0 0 0 1 1 0 1 0 0 0 0 0 0 1 1 1 0 1 0 1 0 0 1 1 0 1 0 0 1 0 0 0 0 1 1 1 0 1 0 0 1 0 0 0 0 1 1 1 0 0 0 0 0 1 1 1 0 1 0 0 0 1 1] level 3, Categories 2
# [2 1 2 2 0 0 2 0 2 2 1 2 2 2 0 0 0 1 0 1 0 1 2 0 0 1 0 2 2 0 1 2 1 1 0 0 0 2 0 2 1 0 1 1 2 1 0 0 0 1 2 2 2 1 0 0 0 1 0 2 1 2 0 0] True vals
# [2 2 2 2 0 0 2 0 2 2 1 2 2 2 0 0 0 1 0 1 0 1 2 0 0 1 0 2 2 0 1 2 1 1 0 0 0 2 0 2 1 0 1 1 2 1 0 0 0 1 2 2 2 1 0 0 0 1 0 2 1 2 0 0] level 3
# [2 1 2 2 0 0 2 0 2 2 1 2 2 2 0 0 0 1 0 1 0 1 1 0 0 1 0 1 2 0 1 1 1 1 0 0 0 2 0 1 1 0 1 1 2 1 0 0 0 1 1 1 1 1 0 0 0 1 0 1 1 1 0 0] level 5