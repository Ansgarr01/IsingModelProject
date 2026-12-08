import numpy as np
from scipy.special import expit

def unpack_parameters(theta, N, n_h, neighbour_pairs):

    n_couplings = len(neighbour_pairs)

    h = theta[:n_h]

    J = np.zeros((N, N))

    # Extract the allowed coupling parameters
    couplings = theta[n_h:n_h + n_couplings]

    # Fill the coupling matrix
    for k, (i, j) in enumerate(neighbour_pairs):

        J[i, j] = couplings[k]
        J[j, i] = couplings[k]

    return J, h

def cost_func(theta, n_h, N, spin, neighbour_pairs,lambda_J, lambda_h):

    M = spin.shape[0]

    # Unpack parameters
    J, h = unpack_parameters(theta, N, n_h, neighbour_pairs)

    # Local effective field
    local_field = spin @ J + h

    # Negative log pseudolikelihood
    z = 2 * spin * local_field

    loss = np.sum(np.logaddexp(0, -z)) / (M * N)

    # L1 regularization for allowed couplings
    i_indices = neighbour_pairs[:, 0]
    j_indices = neighbour_pairs[:, 1]

    couplings = J[i_indices, j_indices]

    reg_J = lambda_J * np.sum(np.abs(couplings))
    reg_h = lambda_h * np.sum(np.abs(h))

    loss += reg_J + reg_h

    # ---------------------------------
    # Analytical gradients
    # ---------------------------------

    d = -2 * spin * expit(-z) / (M * N)

    # Magnetic field gradient
    if n_h == 1:
        grad_h = np.array([np.sum(d)])
    else:
        grad_h = np.sum(d, axis=0)

    grad_h += lambda_h * np.sign(h)

    # Coupling gradients
    grad_couplings = np.sum(
        d[:, i_indices] * spin[:, j_indices]
        +
        d[:, j_indices] * spin[:, i_indices],
        axis=0
    )

    # L1 regularization gradient
    grad_couplings += lambda_J * np.sign(couplings)

    # Combine gradients
    gradient = np.concatenate((
        grad_h,
        grad_couplings
    ))

    return loss, gradient

def cutoff_func(J, neighbourhood, delta=1e-3):
    # J_delta = np.zeros_like(J)
    N = len(J)
    L = int(np.sqrt(N))
    for i in range(1, L):
        for j in range(i+1, L):
            if J[i, j] < delta:
                J[i, j] = 0
                J[j, i] = 0
                ## remove this coupling pair?
                neighbourhood = neighbourhood[~np.all(neighbourhood == [i,j], axis=1)]
    return J, neighbourhood