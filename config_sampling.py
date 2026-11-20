import numpy as np

def local_H(spin, i, j, K, K2, K3):
    L = spin.shape[0]
    
    up = spin[(i-1) % L, j]
    down = spin[(i+1)% L, j]
    left = spin[i, (j-1) % L]
    right = spin[i, (j+1) % L]
    
    up_left = spin[(i-1) % L, (j-1) % L]
    up_right = spin[(i-1) % L, (j+1) % L]
    down_left = spin[(i+1) % L, (j-1) % L]
    down_right = spin[(i+1) % L, (j+1) % L]
    
    upup = spin[(i-2) % L, j]
    downdown = spin[(i+2)% L, j]
    leftleft = spin[i, (j-2) % L]
    rightright = spin[i, (j+2) % L]
    
    s_ij = spin[i,j]
    
    H = -K*s_ij*(up+down+left+right)
    H -= K2*s_ij*(up_left+up_right+down_left+down_right)
    H -= K3*s_ij*(upup+downdown+leftleft+rightright)
    return H

def total_H(spin, K, K2, K3, B):
    L = spin.shape[0]
    total_energy = 0
    for i in range(L):
        for j in range(L):
            total_energy += local_H(spin, i, j , K, K2, K3)
    total_energy /= 2
    total_energy -= B*np.sum(spin)
    return total_energy


def metropolis(spin, K, K2, K3, B):
    L = spin.shape[0]
    N = L*L
    N = int(N)
    a = 0
    for _ in range(N):
        i = np.random.randint(0,L)
        j = np.random.randint(0,L)
        E_before = local_H(spin,i,j,K, K2, K3)
        s = spin[i,j]
        # After
        spin[i,j] *=-1
        E_after = local_H(spin,i,j,K, K2, K3)

        dE = E_after - E_before + 2*B*s
        w = np.exp(-dE)
        u = np.random.rand()
        if dE <= 0 or u < w:
            a += 1 # Accept the move
        else:
            spin[i,j] *= -1 # else flip back
    return spin, a /N
    
def monte_carlo(spin, K , K2, K3, n_therm , n_measure , interval , B):
    # Start running the n_therm iterations
    a_list = []
    file = open("spin_config.txt", "w+")
    obs_interval = 100
    for _ in range (n_therm):
        spin , a = metropolis(spin,K, K2,K3, B)
    
    # n_measure steps to take measurements
    for m in range (n_measure):
        spin, a = metropolis(spin,K,K2,K3,B)
        a_list.append(a)
        if m % interval == 0:
            file.write(str(spin))
    file.close()


def run_simulation(L, n_therm, n_measure, interval, B, T, J, J2, J3):
    print(f'----------- Size = {L} x {L} -----------')
    K = J / T
    K2 = J2 / T
    K3 = J3 / T
    P = B / T
    spin = np.random.choice([-1,1], size = (L,L))
    # Monte Carlo Metropolis
    monte_carlo(spin, K, K2, K3, n_therm, n_measure, interval, P)
    

n_therm = 3000
n_measure = 10000
interval = 10
B = 0.1
J = 2
J2 = -2
J3 = 0
T = 10
L = 8
run_simulation(L, n_therm, n_measure, interval, B, T, J, J2, J3)