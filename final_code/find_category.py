import numpy as np
from inverse_model import cost_func, unpack_parameters
from get_neighbour_indices import neighbour_indices
# from true_code import read_spin_config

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
    # i ,j = neighbourhood
    i, j = neighbourhood[:,0], neighbourhood[:,1]

    same = []
    different = []
    for k in range(n_categories):
        # same[k] = (categories[i] == k) & (categories[j] == k)
        same.append((categories[i] == k) & (categories[j] == k)) ## Previously above
        for l in range(k+1, n_categories):
            if k==l:
                print(f'SHIT: k==l at k=l={k}')
            # different[k] = (categories[i] == k) & (categories[j] == l)
            different.append((categories[i] == k) & (categories[j] == l))

    
    
    return same, different


def estimate_couplings(J, n_categories, categories, neighbourhood): ## should i combine with calc_error?
    J_category = np.zeros((n_categories, n_categories))
    
    same, different = find_same_and_different_categories(n_categories, categories, neighbourhood)

    print(f'different is: {different}')
    # i, j = neighbourhood
    i, j = neighbourhood[:,0], neighbourhood[:,1]

    for k in range(n_categories):
        J_category[k,k] = np.mean(J[i[same[k]], j[same[k]]]) ## previously used above
        for l in range(k+1, n_categories):
            # a = k*n_categories + l
            # b = different[k*n_categories + l]
            # c = i[different[k*n_categories + l]]
            # print("DEBUG 1")
            J_category[k, l] = np.mean(J[i[different[k*n_categories + l]], j[different[k*n_categories + l]]])
            print("DEBUG 2")
    J_category += J_category.T
    return J_category


def calculate_error(J, J_category, n_categories, categories, neighbourhood):
    # i, j = neighbourhood
    i, j = neighbourhood[:,0], neighbourhood[:,1]

    predicted = np.zeros(len(i))
    same, different = find_same_and_different_categories(n_categories, categories, neighbourhood)

    for k in range(n_categories):
        predicted[same[k]] = J_category[k,k]
        for l in range(k+1, n_categories):
            predicted[different[k*n_categories + l]] = J_category[k,l]


    return np.sum((J[i, j] - predicted)**2)



def optimize_categories(J, n_categories, neighbourhood, n_init=30, max_iter=500, random_state=None):
    best_categories, J_category, best_error, J_fitted = 1, 2, 3, 4
    return best_categories, J_category, best_error, J_fitted

def optimize_categories1(N, J, n_categories, neighbourhood, n_init=20, max_iter=500, random_state=None):
    L = int(np.sqrt(N))
    rng = np.random.default_rng(random_state)
    best_error = np.inf
    best_categories = None

    for _run in range(n_init):
        # Random initial assignment.
        categories = rng.integers(0, n_categories, size=N) ## add dependency on more integers ## Check
        
        # Avoid empty groups.
        for k in range(n_categories):
            if not np.any(categories == k):
                categories[k] = k
            # if np.all(categories == k):
                # for kk in range(n_categories):
                #     categories[kk] = kk

        for _iteration in range(max_iter):
            ## call find_same_and_different_categories here?
            J_category = estimate_couplings(J, n_categories, categories, neighbourhood)
            error = calculate_error(J, J_category, n_categories, categories, neighbourhood)
            
            improved = False
            # Try flipping each spin's category.
            order = rng.permutation(N)

            for k in order:

                trial = categories.copy()
                trial[k] = (trial[k]+1)%n_categories

                # Do not allow empty groups.
                if np.all(trial == trial[0]):
                    continue

                ## call find_same_and_different_categories here?
                trial_J_category = estimate_couplings(J, n_categories, trial, neighbourhood)
                trial_error = calculate_error(J, trial_J_category, n_categories, trial, neighbourhood)

                if trial_error < error:
                    categories = trial
                    J_category = trial_J_category
                    error = trial_error
                    improved = True

            if not improved:
                break
            print(error)
        ## call find_same_and_different_categories here?
        best_J_category = estimate_couplings(J, n_categories, categories, neighbourhood)
        best_error = calculate_error(J, best_J_category, n_categories, categories, neighbourhood)

        if error < best_error:
            best_error = error
            best_categories = categories.copy()
    final_J_category = estimate_couplings(J, n_categories, categories, neighbourhood)
    final_error = calculate_error(J, final_J_category, n_categories, categories, neighbourhood)

    J_fitted = np.zeros((N,N))
    for (i, j) in neighbourhood:
        J_fitted[i, j] = J_category[categories[i], categories[j]]
    J_fitted += J_fitted.T
    def _fitted_J():
        # for k, (i, j) in enumerate(neighbourhood):
        #     J[i, j] = couplings[k]
        #     J[j, i] = couplings[k]
        for k, (i, j) in enumerate(neighbourhood):
            for l in range(n_categories):
                if categories[i] == categories[j]:
                    
                    
                    if categories[i] == 0:
                        J_fitted[i,j] = J_category[0,0]
        for (i, j) in neighbourhood:
            J_fitted[i, j] = J_category[categories[i], categories[j]]
        J_fitted += J_fitted.T
        return
    # np.fill_diagonal(J_fitted, np.diag(J))

    return best_categories, final_J_category, final_error, J_fitted

def optimize_2_categories(J, n_init=30, max_iter=500, random_state=None):

    N = len(J)

    rng = np.random.default_rng(random_state)

    # Work with the upper triangle, since J is symmetric.
    J = (J + J.T) / 2

    best_error = np.inf
    best_categories = None

    for _run in range(n_init):

        # Random initial assignment.
        categories = rng.integers(0, 2, size=N) ## add dependency on more integers ## check

        # Avoid empty groups.
        if np.all(categories == 0) or np.all(categories == 1): ## add more groups
            categories[0] = 0
            categories[1] = 1

        for _iteration in range(max_iter):

            J_within, J_between = estimate_couplings(
                J, categories
            )

            old_error = calculate_error(
                J, categories, J_within, J_between
            )

            improved = False

            # Try flipping each spin's category.
            order = rng.permutation(N)

            for k in order:

                trial = categories.copy()
                trial[k] = 1 - trial[k] ## set = (trial[k] +1)%n_categories

                # Do not allow empty groups.
                if np.all(trial == trial[0]):
                    continue

                trial_within, trial_between = estimate_couplings(
                    J, trial
                )

                trial_error = calculate_error(
                    J, trial, trial_within, trial_between
                )

                if trial_error < old_error:
                    categories = trial
                    J_within = trial_within
                    J_between = trial_between
                    old_error = trial_error
                    improved = True

            if not improved:
                break

        # Final parameter estimates.
        J_within, J_between = estimate_couplings(
            J, categories
        )

        error = calculate_error(
            J, categories, J_within, J_between
        )

        if error < best_error:
            best_error = error
            best_categories = categories.copy()

    # Final fitted parameters.
    J_within, J_between = estimate_couplings(
        J, best_categories
    )

    J_fitted = np.where(
        best_categories[:, None] == best_categories[None, :],
        J_within,
        J_between
    )

    np.fill_diagonal(J_fitted, np.diag(J))

    return (
        best_categories,
        J_within,
        J_between,
        best_error,
        J_fitted
    )

def fill():
    J = 'J_matrix'

    K = estimate_n_categories(J)



    categories, B, error, J_fitted = optimize_categories1(J, n_categories=2, neighbourhood='neighbours_indices')
def main():
    J, _, N = read_spin_config("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/J_config_8.txt")
    # J, _, N = read_spin_config("C:/Users/oscar/Desktop/UppsalaUniversitet/ProjectCourseHT26/J_config_10.txt")
    neighbourhood = neighbour_indices(N)
    
    # i, j = np.triu_indices(N, k=1)
    # print(np.triu_indices(N, k=1))
    # print(neighbourhood[:,0], neighbourhood[:,1])
    # print(np.array(
    #         list(zip(*np.triu_indices(N, k=1))),
    #         dtype=int
    #     ))

    # # # # # # J, _, N = read_spin_config("C:/Users/oscar/Desktop/UppsalaUniversitet/ProjectCourseHT26/J_config_10.txt", dtype=float)
    K = estimate_n_categories(J)
    if K != 2:
        print(f'We have different expected to estimated categories.\n{2} expected and {K} estimated.')
    best_categories, final_J_category, final_error, J_fitted = optimize_categories1(N=100, J=J, n_categories=2, neighbourhood=neighbourhood)

    print(f'best_categories are\n{best_categories}\n') ## Get None
    print(f'final_J_category are\n{final_J_category}\n') ## Get some nan:s
    print(f'final_error are\n{final_error}\n') ## get 150.045...
    print(f'J_fitted are\n{J_fitted}\n') ## get some nan:s
    # print(best_categories)
    # print()
    # print(final_J_category)
    # print()
    # print(final_error)
    # print()
    # print(J_fitted)
    print("Finished")

if __name__ == "__main__":
    main()