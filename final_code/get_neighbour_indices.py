import numpy as np

def neighbours(level):
    """
    Return allowed neighbour displacements.
    level:
        1 = rook_1
        2 = bishop_1
        3 = rook_2
        4 = knight_1
        5 = bishop_2
    """
    if not isinstance(level, int) or not 1 <= level <= 5:
        raise ValueError("level must be an integer between 1 and 5 or None")
    
    rook_1 = np.array([(0,1),(1,0)])
    bishop_1 =np.array([(1,1),(1,-1)])
    knight_1 = np.array([(2,1),(1,2),(2,-1),(1,-2)])

    rook_2 = 2 * rook_1
    bishop_2 = 2 * bishop_1

    all_neighbours = [rook_1, bishop_1, rook_2, knight_1, bishop_2]

    return np.concatenate(all_neighbours[:level])


# --------------------------------------------------
# 2. Indices of neighbours
# --------------------------------------------------

def neighbour_indices(N, level=None, periodic_bc=False):
    """
    Calculate all allowed coupling pairs in an L x L lattice.

    Returns:
        neighbour_pairs: array of shape (number_of_pairs, 2)

    Each pair (i, j) represents one independent coupling.
    Only pairs with i < j are included.
    periodic_bc: True/False. Decides if I use periodic BC or not 
    """

    # All-to-all interactions if level in None
    if level is None:
        return np.array(
            list(zip(*np.triu_indices(N, k=1))),
            dtype=int
        )
    
    L = int(np.sqrt(N))
    offsets = neighbours(level)

    neighbour_pairs = set()
    for row in range(L):
        for col in range(L):

            i = row * L + col

            for dr, dc in offsets:

                new_row = row + dr
                new_col = col + dc

                # Ignore positions outside the lattice if non periodic BC
                if not (periodic_bc or (0 <= new_row < L and 0 <= new_col < L)):
                    continue

                j = new_row * L + new_col

                # Corrects positions outside the lattice to the right and down.
                if new_col < 0:
                    j += L
                elif new_col >= L: ## if not (0 <= new_col < L):
                    j -= L
                if new_row >= L: ## previously: if not 0 <= new_row < L:
                    j -= N
                # Store each pair only once
                pair = (min(i, j), max(i, j))

                neighbour_pairs.add(pair)

    return np.array(sorted(neighbour_pairs), dtype=int).reshape(-1, 2)

# a = neighbour_indices(5*5, 1, True)
# print(a)