import numpy as np

def estimate_catagories(J, N, L):
    J_matrix = np.zeros((2,2))
    J_prim = np.zeros((N,2))
    # print(J_prim)
    catagories = np.zeros(N)

    ## Get coupling strengths of each row:
    index = 0 
    for row in J:
        mean = np.sum(row)/(N-1)
        count0 = 0
        count1 = 0
        for value in row:
            if value != 0:
                if value > mean:
                    J_prim[index,0] += value
                    count0 +=1
                else:
                    J_prim[index,1] += value
                    count1 +=1
        # print(f'count0 = {count0} and count1 = {count0}')
        # print(f'J_prim[index, 0] = {J_prim[index, 0]} and J_prim[index, 1] = {J_prim[index, 1]}')
        # print(J_prim[index, 0])
        # J_prim[index, 0] = [x/count0 for x in J_prim[index, 0]]
        
        J_prim[index, 0] /= count0
        J_prim[index, 1] /= count1
        index +=1


    ## set in function and use recursive condition for tolerance.
    def _help(catagories, tol, itteration):
        if tol > 1e1:
            print(f'Catagories are: {catagories}')
            print(f"Wrong tolerance, tol = {tol}")
            raise ValueError('no groups found within acceptable tolerance')
            # return catagories, -1
        for index in range(N):
            if np.isclose(J_prim[index, 0], J_prim[(index+1) %N, 0], rtol=tol) and not np.isclose(J_prim[index, 1], J_prim[(index+1)%N, 1], rtol=tol):
                catagories[index] = 1
            elif np.isclose(J_prim[index, 0], J_prim[(index+1)%N, 1], rtol=tol) and not np.isclose(J_prim[index, 1], J_prim[(index+1)%N, 0], rtol=tol):
                catagories[index] = 1
            elif np.isclose(J_prim[index, 1], J_prim[(index+1)%N, 1], rtol=tol) and not np.isclose(J_prim[index, 0], J_prim[(index+1)%N, 0], rtol=tol):
                    catagories[index] = 1
        
        ii = np.sum(catagories)
        # print(f'catagories = {catagories}')
        if ii == 0 or ii%2 != 0:
            itteration +=1
            print(f'iteration = {itteration}')
            # tol += 1e-3
            tol *= 1.02
            catagories, tol =_help(catagories, tol, itteration)
        return catagories, tol
    tol = 1e-6
    itteration = 0
    catagories, tol = _help(catagories, tol, itteration)

    def _helpen(catagories):
        copy = catagories.copy()
        catagories[0] = 1
        for i in range(N):
            if copy[i] == 0:
                catagories[(i+1)%N] = catagories[i]
            else:
                catagories[(i+1)%N] = abs(catagories[i]-1)
        return catagories
    catagories = _helpen(catagories)
    ## stop recursive
    # if tol == -1:
    #     raise ValueError('no groups found within acceptable tolerance')
    # # catagories = np.reshape(catagories, L)

    ## Calc J_matrix from catagories.
    def _hjelp(J_matrix, catagories):
        count0 = 0
        count1 = 0
        for i in range(N):
            if catagories[i] == 1:
                J_matrix[0,:] += J_prim[i]
                count0 +=1
            else:
                J_matrix[1,:] += J_prim[i]
                count1 +=1
        if count0 != 0:
            J_matrix[0,:] /= count0
        if count0 != 1:
            J_matrix[1,:] /= count1
        if np.isclose(J_matrix[0, 0], J_matrix[1, 0], rtol=tol):
            var = J_matrix[1, 0]
            J_matrix[1, 0] = J_matrix[1,1]
            J_matrix[1, 1] = var
        elif np.isclose(J_matrix[0, 1], J_matrix[1, 1], rtol=tol):
            var = J_matrix[0, 0]
            J_matrix[0, 0] = J_matrix[0,1]
            J_matrix[0, 1] = var
        elif np.isclose(J_matrix[0, 0], J_matrix[1, 1], rtol=tol):
            var = J_matrix[:, 0]
            J_matrix[:, 0] = J_matrix[:, 1]
            J_matrix[:, 1] = var
        var_v1 = (J_matrix[0, 1] + J_matrix[1, 0])/2
        J_matrix[0, 1] = J_matrix[1, 0] = var_v1            
        return J_matrix
    J_matrix = _hjelp(J_matrix, catagories)
    return catagories, tol, J_matrix

with open("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/J_config.txt", "r") as file:
    data = file.read()
values = []
assa = data.split("][")
for a in assa:
    a.replace("[", " ").replace("]"," ")
    b = np.array(a.replace("[","").replace("]"," ").split(), dtype=float)
    values.append(b)
N = len(values)
L = int(np.sqrt(N))
if L != 8:
    L = 8
    print("hahahah")
values = np.array(values).reshape(N,N)

# asd = [100, 100]
# asd = [x / 10 for x in asd]
# print(asd)

# print( 1e-4 * 1000)

cata, tol, J_matrix = estimate_catagories(values, N, L)
cata = np.where(cata == 0, 1, -1)
print(f'Catagories are:\n{cata}')
print(f'Our coupling matrix J is:\n{J_matrix}')
print(f'Final relative tolerance became: {tol}')
print(np.sum(cata))