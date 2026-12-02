
import numpy as np
import re


# --------------------------------------------------
# 1. Read coupling matrix
# --------------------------------------------------

def read_coupling_matrix(filename):

    with open(filename, "r") as file:
        data = file.read()

    rows = re.split(r"\]\s*\[", data.strip())

    values = []

    for row in rows:
        row = row.replace("[", "").replace("]", "")
        row = row.replace(",", " ")
        values.append(np.fromstring(row, sep=" "))

    if len(set(len(row) for row in values)) != 1:
        raise ValueError("Rows have different lengths.")

    J = np.array(values, dtype=float)

    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("Matrix must be square.")

    return J


# --------------------------------------------------
# 2. Calculate model parameters
# --------------------------------------------------

def estimate_couplings(J, categories):

    N = len(J)

    i, j = np.triu_indices(N, k=1)

    within = categories[i] == categories[j]
    between = ~within

    J_within = np.mean(J[i[within], j[within]])
    J_between = np.mean(J[i[between], j[between]])

    return J_within, J_between


# --------------------------------------------------
# 3. Calculate fitting error
# --------------------------------------------------

def calculate_error(J, categories, J_within, J_between):

    i, j = np.triu_indices(len(J), k=1)

    predicted = np.where(
        categories[i] == categories[j],
        J_within,
        J_between
    )

    return np.sum((J[i, j] - predicted)**2)


# --------------------------------------------------
# 4. Iterative categorization
# --------------------------------------------------

def optimize_categories(J, n_init=30, max_iter=500,
                         random_state=None):

    N = len(J)

    rng = np.random.default_rng(random_state)

    # Work with the upper triangle, since J is symmetric.
    J = (J + J.T) / 2

    best_error = np.inf
    best_categories = None

    for run in range(n_init):

        # Random initial assignment.
        categories = rng.integers(0, 2, size=N)

        # Avoid empty groups.
        if np.all(categories == 0) or np.all(categories == 1):
            categories[0] = 0
            categories[1] = 1

        for iteration in range(max_iter):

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
                trial[k] = 1 - trial[k]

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


# --------------------------------------------------
# 5. Run
# --------------------------------------------------

J = read_coupling_matrix("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/J_config.txt")

categories, J_within, J_between, error, J_fitted = (
    optimize_categories(
        J,
        n_init=30,
        max_iter=500,
        random_state=42
    )
)

print("Category A:", np.where(categories == 0)[0])
print("Category B:", np.where(categories == 1)[0])

print("Within coupling:", J_within)
print("Between coupling:", J_between)

print("Fitting error:", error)

print("Fitted matrix:")
print(J_fitted)
