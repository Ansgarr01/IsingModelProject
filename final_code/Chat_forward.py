import numpy as np
from get_neighbour_indices import neighbour_indices

def build_J_matrix(cata, category_couplings, neighbour_indice):

    L = cata.shape[0]
    N = L * L

    n_category = category_couplings.shape[0]

    if category_couplings.shape != (n_category, n_category):
        raise ValueError("Category coupling matrix must be square.")

    if not np.allclose(category_couplings, category_couplings.T):
        raise ValueError("Category coupling matrix must be symmetric.")

    if np.any(cata < 0) or np.any(cata >= n_category):
        raise ValueError("Invalid category index.")

    neighbour_indice = np.asarray(neighbour_indice, dtype=int)

    if neighbour_indice.ndim != 2 or neighbour_indice.shape[1] != 2:
        raise ValueError("Neighbour indices must have shape (n_pairs, 2).")

    if np.any(neighbour_indice < 0) or np.any(neighbour_indice >= N):
        raise ValueError("Neighbour index outside system bounds.")

    cata_flat = cata.flatten()

    J_matrix = np.zeros((N, N))

    for i, j in neighbour_indice:

        if i == j:
            raise ValueError("A spin cannot be its own neighbour.")

        J_ij = category_couplings[cata_flat[i], cata_flat[j]]

        J_matrix[i, j] = J_ij
        J_matrix[j, i] = J_ij

    return J_matrix


def metropolis(spin, J_matrix, P):
    L = spin.shape[0]
    N = L * L

    spin_flat = spin.reshape(-1)
    accepted = 0

    for _ in range(N):
        i = np.random.randint(0, N)

        s = spin_flat[i]

        # Calculate energy difference
        local_field = np.dot(J_matrix[i], spin_flat)
        dE = 2 * s * (local_field + P)

        # Metropolis acceptance
        if dE <= 0 or np.random.rand() < np.exp(-dE):
            spin_flat[i] *= -1
            accepted += 1

    return spin, accepted / N

def monte_carlo(spin, J_matrix, n_therm, n_measure, interval, P):

    a_list = []
    #######################################################################################################################################
    with open(file_place + "spin_config_"+str(L)+".txt", "w+") as file:
    #######################################################################################################################################
        # Thermalization
        for _ in range(n_therm):
            spin, _ = metropolis(spin, J_matrix, P)

        # Measurements
        for m in range(n_measure):
            spin, a = metropolis(spin, J_matrix, P)
            a_list.append(a)

            if m % interval == 0:
                file.write(str(spin))

    return spin, np.mean(a_list)


def run_simulation(L, n_therm, n_measure, interval,
                   B, T, category_couplings,
                   n_neighbours=1, Finished_J_matrix=None):

    print(f'----------- Size = {L} x {L} -----------')

    N = L * L

    # Initialize system
    spin = np.random.choice([-1, 1], size=(L, L))

    if Finished_J_matrix is None:

        # Generate categories
        n_category = category_couplings.shape[0]
        cata = np.random.randint(0, n_category, size=(L, L))

        # Get neighbour indices
        neighbour_indice = neighbour_indices(N, n_neighbours)

        # Construct coupling matrix
        J_matrix = build_J_matrix(
            cata,
            category_couplings,
            neighbour_indice
        )
        #######################################################################################################################################
        np.savetxt(file_place + "True_categories_"+ str(L) + ".txt", cata, fmt="%d")
        #######################################################################################################################################
    else:

        # Use predefined coupling matrix
        J_matrix = np.asarray(Finished_J_matrix, dtype=float)

        if J_matrix.shape != (N, N):
            raise ValueError(
                f"Finished_J_matrix must have shape {(N, N)}"
            )

        if not np.allclose(J_matrix, J_matrix.T):
            raise ValueError("Finished_J_matrix must be symmetric.")

        if not np.allclose(np.diag(J_matrix), 0):
            raise ValueError("Finished_J_matrix must have a zero diagonal.")

    # Temperature scaling
    K_matrix = J_matrix / T
    P = B / T

    # Run Monte Carlo
    spin, acceptance = monte_carlo(
        spin,
        K_matrix,
        n_therm,
        n_measure,
        interval,
        P
    )

    print("Mean acceptance rate:", acceptance)

    return spin, J_matrix


file_place = "C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/Data/"
## HERE I RUN THE CODE 
n_therm = 3000
n_measure = 20000
interval = 5

B = 0.1
T = 10

L = 4

n_category = 2
category_couplings = np.array([
#     [ 2.0, -1.0,  0.5],
#     [-1.0,  3.0, -2.0],
#     [ 0.5, -2.0,  1.0]
      [2.0, -1.0],
      [-1.0, 2.0]
])

# Use category-based couplings
spin, J_matrix = run_simulation(
    L,
    n_therm,
    n_measure,
    interval,
    B,
    T,
    category_couplings,
    n_neighbours=1
)

# Alternatively, use a predefined coupling matrix
# spin, J_matrix = run_simulation(
#     L,
#     n_therm,
#     n_measure,
#     interval,
#     B,
#     T,
#     category_couplings=None,
#     Finished_J_matrix=your_finished_matrix
# )