import numpy as np
from inverse_model import cost_func, unpack_parameters
from get_neighbour_indices import neighbour_indices

def estimate_n_categories(J, max_categories=10):

    eig = np.linalg.eigvalsh(J)

    eig_sorted = np.sort(np.abs(eig))[::-1]

    gaps = eig_sorted[:-1] - eig_sorted[1:]

    search_limit = min(max_categories, len(gaps))

    gap_index = np.argmax(gaps[:search_limit])

    return gap_index + 1

def find_same_and_different_categories(n_categories, categories, neighbourhood):
    i, j = neighbourhood[:,0], neighbourhood[:,1]

    ci = categories[i]
    cj = categories[j]

    same = []
    different = []
    for k in range(n_categories):
        same.append((ci == k) & (cj == k))
        for l in range(k+1, n_categories):
            different.append((((ci == k) & (cj == l)) | ((ci == l) & (cj == k))))
    return same, different


def estimate_couplings(J, n_categories, categories, neighbourhood):
    J_category = np.zeros((n_categories, n_categories))
    
    same, different = find_same_and_different_categories(n_categories, categories, neighbourhood)

    i, j = neighbourhood[:,0], neighbourhood[:,1]

    index = 0
    for k in range(n_categories):
        if np.any(same[k]):
            J_category[k,k] = np.mean(J[i[same[k]], j[same[k]]]) 
        for l in range(k+1, n_categories):
            if np.any(different[index]):
                var = np.mean(J[i[different[index]], j[different[index]]])
                J_category[k, l] = var
                J_category[l, k] = var
                index+=1
    return J_category


def calculate_error(J, J_category, categories, neighbourhood):
    i, j = neighbourhood[:,0], neighbourhood[:,1]
    predicted = J_category[categories[i], categories[j]]
    return np.sum((J[i, j] - predicted)**2)

def optimize_categories(N, J, n_categories, neighbourhood, n_init=30, max_iter=500, random_state=None):
    if n_categories < 1 or n_categories > N:
        raise ValueError("Invalid number of categories.")
    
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
        
        J_category = estimate_couplings(J, n_categories, categories, neighbourhood)
        error = calculate_error(J, J_category, categories, neighbourhood)
        for _iteration in range(max_iter):
            
            improved = False
            # Try flipping each spin's category.
            order = rng.permutation(N)

            for k in order:
                # Do not allow empty groups.
                if np.count_nonzero(categories == categories[k]) == 1:
                    continue

                for h in range(n_categories-1):
                    trial = categories.copy()
                    trial[k] = (trial[k]+1)%n_categories

                    trial_J_category = estimate_couplings(J, n_categories, trial, neighbourhood)
                    trial_error = calculate_error(J, trial_J_category, trial, neighbourhood)
                    
                    if trial_error < error:
                        categories = trial
                        J_category = trial_J_category
                        error = trial_error
                        improved = True
            if not improved:
                break

        if error < best_error:
            best_error = error
            best_categories = categories.copy()

    ## Best Values
    best_J_category = estimate_couplings(J, n_categories, best_categories, neighbourhood)
    # final_J_category = estimate_couplings(J, n_categories, best_categories, neighbourhood)
    # final_error = calculate_error(J, final_J_category, best_categories, neighbourhood) ## UNNEEDED CALL


    J_fitted = np.zeros((N,N))
    for (i, j) in neighbourhood:
        J_fitted[i, j] = best_J_category[best_categories[i], best_categories[j]]
    J_fitted += J_fitted.T

    return best_categories, best_J_category, best_error, J_fitted