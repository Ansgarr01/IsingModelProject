import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def read_data(filename):
    with open(filename, "r") as file:
        data = file.read()

    first_row = data.split("\n")[0]
    first_row = first_row.replace("[", "").replace("]", "")
    n = len(first_row.split())

    values = np.fromstring(
        data.replace("[", " ").replace("]", " "),
        sep=" ",
        dtype=int
    )

    M = len(values) // (n*n)

    if len(values) != M*n*n:
        raise ValueError("Invalid number of spin values")

    return values.reshape(M, n, n), n


def get_neighbours(L, n_J):
    """
    Generate the interaction pairs for a periodic L x L lattice.

    n_J = 4: nearest neighbours
    n_J = 8: nearest + diagonal neighbours
    n_J = 12: previous + distance-two horizontal/vertical
    """

    N = L * L

    # Possible neighbour offsets, ordered by distance
    offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),

        (-1, -1), (-1, 1), (1, -1), (1, 1),

        (-2, 0), (2, 0), (0, -2), (0, 2),
    ]

    if n_J > len(offsets):
        raise ValueError("n_J is too large for the defined offsets")

    J_mask = np.zeros((N, N), dtype=bool)

    for i in range(L):
        for j in range(L):
            # spin (flattened)
            k = i * L + j

            for di, dj in offsets[:n_J]:
                # neighbour of k
                ni = (i + di) % L
                nj = (j + dj) % L
                # neighbour of k flattened
                l = ni * L + nj

                if k != l:
                    J_mask[k, l] = True
                    J_mask[l,k] = True

    return J_mask

def get_J_matrix(theta, N, i_idx, j_idx):

    B = theta[:N]
    J_values = theta[N:]

    J = np.zeros((N, N))

    J[i_idx, j_idx] = J_values
    J[j_idx, i_idx] = J_values

    return B, J


def pseudolikelihood(theta, configurations, N, i_idx, j_idx):
    B, J = get_J_matrix(theta, N, i_idx, j_idx)

    h = B + configurations @ J
    
    loss = np.sum(np.log(1+np.e**(-2*configurations*h))) / len(configurations)
    
    return loss


def main():

    # Read data
    file = "spin_config.txt"
    values, n = read_data(file)

    M = len(values)
    N = n*n
    L = n
    n_J = 8

    spin = values.reshape(M, N)

    J_mask = get_neighbours(L, n_J)

    # Extract allowed pairs (i,j), with i < j
    i_idx, j_idx = np.where(np.triu(J_mask, k=1))

    n_interactions = len(i_idx)

    print("Number of interactions:", n_interactions)

    print("Lattice size:", n, "x", n)
    print("Configurations:", M)
    print("Number of spins:", N)

    n_params = N + n_interactions

    # Initial guess
    theta0 = np.zeros(n_params)

    result = minimize(pseudolikelihood,theta0,args=(spin, N, i_idx, j_idx),method="L-BFGS-B",options={"maxiter": 10000,"maxfun": 200000})

    theta_est = result.x

    B_est = theta_est[:N]
    J_values_est = theta_est[N:]
    
    J_est = np.zeros((N, N))
    J_est[i_idx, j_idx] = J_values_est
    J_est[j_idx, i_idx] = J_values_est

    print("\nOptimization:")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Loss:", result.fun)

    print("\nEstimated parameters:")
    print("B =", B_est)
    print(f"Mean B: {np.mean(B_est)}")
    print("J1 =", J_est)
    
    plt.figure(figsize=(7, 6))
    plt.imshow(J_est, cmap="coolwarm")
    plt.colorbar(label="Estimated coupling")
    plt.xlabel("Spin j")
    plt.ylabel("Spin i")
    plt.title("Estimated interaction matrix")
    
    choose_spin = 28
    J_local = J_est[choose_spin, :].reshape(L, L)

    print(f"\nInteractions of spin {choose_spin} with all spins:")
    print(np.round(J_local, 4))

    print("Fraction of positive spins:", np.mean(spin == 1))
    print("Fraction of negative spins:", np.mean(spin == -1))

    return B_est, J_est


if __name__ == "__main__":
    main()
    plt.show()