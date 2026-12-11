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

def neighbour_indices(N, level=None, periodic_bc=True, Dim = [False, False]):
    """
    Calculate all allowed coupling pairs in an L x L lattice.

    Returns:
        neighbour_pairs: array of shape (number_of_pairs, 2)

    Each pair (i, j) represents one independent coupling.
    Only pairs with i < j are included.
    periodic_bc: True/False. Decides if I use periodic BC or not 
    Dim is the 2D rid dimensions. Expected input: [row_length, column_length]
    """

    # All-to-all interactions if level in None
    if level is None:
        return np.array(
            list(zip(*np.triu_indices(N, k=1))),
            dtype=int
        )

    if not Dim[0]:
        L1 = int(np.sqrt(N)) 
        L2=L1
        if L1*L1 != N:
            raise ValueError('We are not working with a symmetrical 2D grid!')
    else:
        L1 = Dim[0]
        L2 = Dim[1]
        if L1*L2 != N:
            raise ValueError('Wrong dimensions for 2D grid!')
    offsets = neighbours(level)

    neighbour_pairs = set()
    for row in range(L1):
        for col in range(L2):

            i = row * L1 + col

            for dr, dc in offsets:

                new_row = row + dr
                new_col = col + dc

                if periodic_bc:
                    new_row %= L1
                    new_col %= L2
                elif not (0 <= new_row < L1 and 0 <= new_col < L2):
                    continue

                # # Ignore positions outside the lattice if non periodic BC
                # if not (periodic_bc or (0 <= new_row < L1 and 0 <= new_col < L2)):
                #     continue
                
                j = new_row * L1 + new_col

                # Corrects positions outside the lattice to the right and down.
                # if new_col < 0:
                #     j += L2
                # elif new_col >= L2: ## if not (0 <= new_col < L):
                #     j -= L2
                # if new_row >= L1: ## previously: if not 0 <= new_row < L:
                #     j -= N
                # Store each pair only once
                pair = (min(i, j), max(i, j))

                neighbour_pairs.add(pair)

    return np.array(sorted(neighbour_pairs), dtype=int).reshape(-1, 2)