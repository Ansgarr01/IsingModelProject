import numpy as np
from inverse_model import cost_func, unpack_parameters
from get_neighbour_indices import neighbour_indices

def read_spin_config(filename):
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
        b = np.array(a.replace("[", " ").replace("]"," ").split(), dtype=float)
        values.append(b)
    values = np.array(values)

    M, N = values.shape
    return values, M, N

def estimate_n_categories(J, max_categories=10):
    eig, _ = np.linalg.eig(J)
    eig_sorted = np.sort(abs(eig))
    gaps = eig_sorted[:-1] - eig_sorted[1:]
    print(f'gaps is {len(gaps)} long and looks like: {gaps[0:9]}')

    search_limit = min(max_categories, len(gaps))
    # gaps_to_check = gaps[:search_limit]
    gaps_to_check = np.sort(gaps)[:search_limit]
    # print(f'gaps_to_check is {len(gaps_to_check)} long and looks like: {gaps_to_check}')
    gaps_to_check = abs(gaps_to_check)
    # print(f'abs gaps_to_check is: {gaps_to_check}')


    # print(np.argmax(gaps_to_check))
    # Find the largest gap
    n_categories = np.argmax(gaps_to_check) + 1
    # print(f'n_categories = {n_categories}')

    return n_categories

def find_same_and_different_categories(n_categories, categories, neighbourhood):
    i, j = neighbourhood
    same = []
    different = []
    # for k in range(n_categories):
    #     # same[k] = (categories[i] == k) & (categories[j] == k)
    #     same.append((categories[i] == k) & (categories[j] == k))

    for k in range(n_categories):
        # same[k] = (categories[i] == k) & (categories[j] == k)
        same.append((categories[i] == k) & (categories[j] == k)) ## Previously above
        for l in range(k+1, n_categories):
            if k==l:
                print(f'SHIT: k==l at k=l={k}')
            # different[k] = (categories[i] == k) & (categories[j] == l)
            different.append((categories[i] == k) & (categories[j] == l))
    
    return same, different


def estimate_couplings(J, n_categories, categories, neighbourhood):
    J_category = np.zeros((n_categories, n_categories))
    
    same, different = find_same_and_different_categories(n_categories, categories, neighbourhood)
    
    # N = len(J)
    # i, j = np.triu_indices(N, k=1)
    i, j = neighbourhood


    # for k in range(n_categories):
    #     J_category[k,k] = np.mean(J[i[same[k]], j[same[k]]])
    
    for k in range(n_categories):
        J_category[k,k] = np.mean(J[i[same[k]], j[same[k]]]) ## previously used above
        for l in range(k+1, n_categories):
            J_category[k, l] = np.mean(J[i[different[k*n_categories + l]], j[different[k*n_categories + l]]])
    J_category += J_category.T
    return J_category

    same_A = (categories[i] == 0) & (categories[j] == 0)
    same_B = (categories[i] == 1) & (categories[j] == 1)
    between = categories[i] != categories[j]
    J_AA = np.mean(J[i[same_A], j[same_A]])
    J_BB = np.mean(J[i[same_B], j[same_B]])
    J_AB = np.mean(J[i[between], j[between]])
    return J_category

def calculate_error(J, J_category, n_categories, categories, neighbourhood):
    i, j = neighbourhood

    predicted = np.zeros(len(i))
    same, different = find_same_and_different_categories(n_categories, categories, neighbourhood)
    # same = []
    # different = []
    # for k in range(n_categories):
    #     # same[k] = (categories[i] == k) & (categories[j] == k)
    #     same.append((categories[i] == k) & (categories[j] == k))

    # for k in range(n_categories):
    #     for l in range(k+1, n_categories):
    #         if k==l:
    #             print(f'SHIT: k==l at k=l={k}')
    #         # different[k] = (categories[i] == k) & (categories[j] == l)
    #         different.append((categories[i] == k) & (categories[j] == l))
    for k in range(n_categories):
        predicted[same[k]] = J_category[k,k]
        for l in range(k+1, n_categories):
            predicted[different[k*n_categories + l]] = J_category[k,l]

    # predicted[same_A] = J_AA
    # predicted[same_B] = J_BB
    # predicted[between] = J_AB

    return np.sum((J[i, j] - predicted)**2)

def optimize_categories(J, n_categories, neighbourhood, n_init=30, max_iter=500, random_state=None):
    categories, error, J_fitted, J_category = 1, 2, 3, 4
    return categories, error, J_fitted, J_category

def optimize_categories1(J, n_categories, neighbourhood, n_init=30, max_iter=500, random_state=None):
    
    
    
    best_categories, J_category, best_error, J_fitted = 1, 2, 3, 4
    return best_categories, J_category, best_error, J_fitted

def fill():
    J = 'J_matrix'

    K = estimate_n_categories(J)



    categories, B, error, J_fitted = optimize_categories1(J, n_categories=2, neighbourhood='neighbours_indices')
def main():
    J, _, N = read_spin_config("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/J_config_10.txt")
    neighbourhood = neighbour_indices(N)
    # # # # # # J, _, N = read_spin_config("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/J_config_10.txt", dtype=float)
    K = estimate_n_categories(J)
    categories, B, error, J_fitted = optimize_categories1(J, n_categories=2, neighbourhood=neighbourhood)

# if __name__ == "__main__":
#     main()