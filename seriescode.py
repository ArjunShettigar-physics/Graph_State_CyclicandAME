import numpy as np
from itertools import combinations, product

N = 18 #number of qudits in graph state (has to even)
D = 5 #dimension of qudit (prime)

M        = N // 2 
NUM_FREE = M - 1 

#this function prepares the subset of 
#generating rows which are a constant away from all possible generating rows
def generate_canonical_rows(nf, p): #nf is the length of the generatinf row- form 2m tensor, nf=m-1, p is the local dimension
    rows = []
    for k in range(nf):
        n_tail = nf - k - 1
        for tail in product(range(p), repeat=n_tail): #gives tuple of lengh n_tail where each element is taken from the set Z_p
            rows.append([0] * k + [1] + list(tail)) 
    return np.array(rows, dtype=np.int32)


def make_bipartitions(n, m): #here we make the bipartitions of n into m and n-m--->here m=n/2 
    K_list = [k for k in combinations(range(n), m) if 0 in k] #gives a list of tuples which contain nCm possible combinations of choosing n things our of 1,2,...,n-1-this forms our rows
    K = np.array(K_list, dtype=np.int32) # convertes everything in K to np array
    C = np.zeros_like(K) #gives all 0 np array of same shape and size as K
    for s, row in enumerate(K_list): #gives idexing to each element of Klist, s is the index and row is the element(tuple)
        C[s] = sorted(set(range(n)) - set(row)) #gives a list of complementary column numbers corresponding to the chosen row ensumerated by s
    return K, C # we get a np.array of columns and complenetary rows


def build_matrix(vals, n, d): #vals is an element of the generating row, n is N- the total number of qudits and d is the local dimension
    nf = len(vals)  #this should ofcourse be m-1
    A  = np.zeros((n, n), dtype=np.int32) 
    A[0, 1:] = 1
    for idx in range(nf):#preparing the second row of the adj matrix
        A[1, 2 + idx]     = vals[idx]
        A[1, n - 1 - idx] = vals[idx]
    for i in range(2, n):#makes the upper triangular part
        if n - i - 1 > 0:
            A[i, i + 1:] = A[1, 2 : n - i + 1]
    iu = np.triu_indices(n, k=1)
    A[iu[1], iu[0]] = A[iu[0], iu[1]]#makes symmetric matrix
    return A % d


def gfp_rank(mat, m, p): #here we find the rank
    L  = mat.astype(np.int64).copy()
    pp = p * p
    rk = 0
    for c in range(m): #the column
        piv = -1
        for row in range(rk, m): 
            if L[row, c] != 0:
                piv = row
                break
        if piv < 0:
            continue
        if piv != rk:
            L[[rk, piv]] = L[[piv, rk]] #exchanges the pivot row with the first row
        inv = pow(int(L[rk, c]), p - 2, p)  #finds inverse in Z_p--->follows from fermat's little theorem
        L[rk] = (L[rk] * inv) % p #makes pivot element 1
        for row in range(m): # make the column in consideration all 0 except the pivot element
            if row != rk and L[row, c] != 0:
                fac = int(L[row, c])
                L[row] = (L[row] - fac * L[rk] + pp) % p  # +pp ensures that proper modulo is done
        rk += 1 #in the next column we check from the second row for the pivot and so on for the rest of the iteations
        if rk == m:
            break
    return rk # gives the rank finally


def is_ame(mat, K, C, m, p): #checks if it is ame- mat is the matrix, K is the rwo list, C is the column list, m=N/2 and size of each submatrix, p is the local dimension
    for s in range(len(K)): #checks for each biparition of size N/2 is we hae full rank
        if gfp_rank(mat[np.ix_(K[s], C[s])], m, p) < m: 
            return False
    return True


def main():
    all_vals = generate_canonical_rows(NUM_FREE, D) #makes generating rows of size m-1 with elements belonging to Z_d
    K, C     = make_bipartitions(N, M)  #K are rows and C are complementary columns
    ame_list = [] 

    for vals in all_vals: 
        mat = build_matrix(vals, N, D) #using canonical rows builds the matrix
        if is_ame(mat, K, C, M, D):
            ame_list.append(mat.copy()) #if for every submatrix the rank is m then appends a copy of that matrix to the list

    print(f"Found {len(ame_list)} AME({N},{D}) graph state(s).")

    if ame_list: 
        out = np.stack(ame_list)
        np.save(f"ame_{N}_{D}.npy", out)


if __name__ == "__main__":
    main()
