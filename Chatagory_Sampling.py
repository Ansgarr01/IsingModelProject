import numpy as np

def catagories(cata, spin, i, j, K1, K2, K12):
    ## I want catagories as 1 or -1. Then i can take 'my thing' * catagories and get '1' if the same, and '-1' if different.
    L = spin.shape[0]
    cata_ij = cata[i,j]
    coupling = cata_ij * cata
    s_ij = spin[i,j]
    same = -s_ij
    different = 0
    for k in range(L):
        for l in range(L):
            if coupling[k,l] < 0:
                different += spin[k,l]
            else:
                same += spin[k,l]
    if cata[i,j] < 0:
        H = - K2*s_ij*same
    else:
        H = - K1*s_ij*same
    H -= K12*s_ij*different
    return H


# def total_H(spin, K, K2, K3, B):
#     L = spin.shape[0]
#     total_energy = 0
#     for i in range(L):
#         for j in range(L):
#             total_energy += local_H(spin, i, j , K, K2, K3)
#     total_energy /= 2
#     total_energy -= B*np.sum(spin)
#     return total_energy


def metropolis(cata, spin, K1, K2, K12, B):
    L = spin.shape[0]
    N = L*L
    N = int(N)
    a = 0
    for _ in range(N):
        i = np.random.randint(0,L)
        j = np.random.randint(0,L)
        E_before = catagories(cata, spin,i,j,K1, K2, K12)
        s = spin[i,j]
        # After
        spin[i,j] *=-1
        E_after = catagories(cata, spin,i,j,K1, K2, K12)

        dE = E_after - E_before + 2*B*s
        w = np.exp(-dE)
        u = np.random.rand()
        if dE <= 0 or u < w:
            a += 1 # Accept the move
        else:
            spin[i,j] *= -1 # else flip back
    return spin, a /N
    
def monte_carlo(cata, spin, K1 , K2, K12, n_therm , n_measure , interval , B):
    # Start running the n_therm iterations
    a_list = []
    file = open("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/spin_config_cata_10.txt", "w+")
    # file.write('[')
    obs_interval = 100
    for _ in range (n_therm):
        spin , a = metropolis(cata, spin, K1, K2, K12, B)
    
    # n_measure steps to take measurements
    for m in range (n_measure):
        spin, a = metropolis(cata, spin, K1, K2, K12, B)
        a_list.append(a)
        if m % interval == 0:
            file.write(str(spin))
    #         file.write(',')
    # file.write(']')
    file.close()


def run_simulation(L, n_therm, n_measure, interval, B, T, J1, J2, J12):
    print(f'----------- Size = {L} x {L} -----------')
    K1 = J1 / T
    K2 = J2 / T
    K12 = J12 / T
    P = B / T
    spin = np.random.choice([-1,1], size = (L,L))
    cata = np.random.choice([-1,1], size = (L,L))
    file = open("C:/Users/oscar/Desktop/SchoolRelated/ProjectCourseHT26/IsingModelProject/True_catagories_10.txt", "w+")
    file.write(str(cata))
    file.close()
    # print(cata)
    print('Sum is:', np.sum(cata))
    # Monte Carlo Metropolis
    monte_carlo(cata, spin, K1, K2, K12, n_therm, n_measure, interval, P)
    

n_therm = 3000
n_measure = 20000
interval = 5
B = 0.1
J1 = 2
J2 = -2
J12 = -1
T = 10
L = 10
run_simulation(L, n_therm, n_measure, interval, B, T, J1, J2, J12)