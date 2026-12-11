import numpy as np
from scipy.special import expit

def unpack_parameters(theta, N, n_h, neighbourhood):

    n_couplings = len(neighbourhood)

    h = theta[:n_h]

    J = np.zeros((N, N))

    # Extract the allowed coupling parameters and set as values in J
    couplings = theta[n_h:n_h + n_couplings]
    for k, (i, j) in enumerate(neighbourhood):

        J[i, j] = couplings[k]
        J[j, i] = couplings[k]

    return J, h

def cost_func(theta, n_h, N, spin, neighbourhood, lambda_J, lambda_h):

    M = spin.shape[0]

    # Unpack parameters
    J, h = unpack_parameters(theta, N, n_h, neighbourhood)

    # Local effective field
    local_field = spin @ J + h

    # Negative log pseudolikelihood
    z = 2 * spin * local_field

    loss = np.sum(np.logaddexp(0, -z)) / (M * N)

    # L1 regularization for allowed couplings
    i = neighbourhood[:, 0]
    j = neighbourhood[:, 1]

    couplings = J[i, j]

    reg_J = lambda_J * np.sum(np.abs(couplings))
    reg_h = lambda_h * np.sum(np.abs(h))

    loss += reg_J + reg_h

    # ---------------------------------
    # Analytical gradients
    # ---------------------------------

    d = -2 * spin * expit(-z) / (M * N)

    # Magnetic field gradient + L1 regularization gradient
    if n_h == 1:
        grad_h = np.array([np.sum(d)])
    else:
        grad_h = np.sum(d, axis=0)
    grad_h += lambda_h * np.sign(h)

    # Coupling gradients + L1 regularization gradient
    grad_couplings = np.sum(d[:,i]*spin[:,j] + d[:,j]*spin[:,i], axis=0)
    grad_couplings += lambda_J * np.sign(couplings)

    # Combine gradients
    gradient = np.concatenate((grad_h, grad_couplings))

    return loss, gradient

def cutoff_func(J, neighbourhood, delta=1e-3):
    N = len(J)
    for i in range(1, N):
        for j in range(i+1, N):
            if abs(J[i, j]) < delta:
                J[i, j] = 0
                J[j, i] = 0
                # remove this coupling pair
                neighbourhood = neighbourhood[~np.all(neighbourhood == [i,j], axis=1)]
    return J, neighbourhood