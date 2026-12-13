# -*- coding: utf-8 -*-
"""
Created on Tue May  5 23:17:08 2026

@author: gulam
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import quad, dblquad, tplquad
import math
import sympy as sp
from sympy import symbols, simplify, Poly
from tabulate import tabulate
from prettytable import PrettyTable

meu=1
gamma=1.5
N=1024
m=2
T=1
beta=3/5
beta1=1/15
beta2=1/27
beta_n=[beta1,beta2]

## Collocation Parameters

def tau_j(n):
    if n==0:
        return 1/4
    if n == 1:
        return 3/4
    # if n == 2:
    #     return 1


# No of terms on L.H.S

nu = len(beta_n)

# Variable coefficients

def b(k,t):
    if k == 0:
        return t**(7/2)*np.cos(t)
    elif k == 1:
        return t**(21/6) + 1/2
    
def b_0(t):
    return t**(16/5) + 1/4

# Core function

def core(x):
    return x**(-beta)

def phi(x,k):
    return (1/math.gamma(beta-beta_n[k]))*(1-x)**(beta-beta_n[k]-1)*x**(-beta)

def phi_beta(x):
    phi_beta_integrand = lambda y : (1/math.gamma(beta))*core(y)*(y-x)**(beta-1)*x**(-beta)
    return quad(phi_beta_integrand, x, 1)[0]

def f(x):
    return x**(19/6)*np.cos(x) + (1/20)*x**(10/3) + 1/15


def hat_core(x):
    hat_core_integrand = lambda y : core(y)*y**(x)
    return quad(hat_core_integrand, 0, 1)[0]


def Exis_Uni_Cond(k, beta, beta_n):
    sum = b_0(0)*hat_core(k)*(math.gamma(k-beta+1)/math.gamma(k+1))
    for k in range(nu):
        sum += b(k, 0)*(math.gamma(k-beta+1)/math.gamma(k-beta_n[k]+1))
    return sum
    


for k in range(m+1):
    print(f"R_{k}=", Exis_Uni_Cond(k, beta, beta_n))




#%%


                                    # NUMERICAL METHOD
# Modified Graded Meshes
 
# Mod_grad_mesh_1=T/N

def Mod_grad_mesh(n,N):
    if n==0:
        return 0
    else:
        return T/N + (T-T/N)*((n-1)/(N-1))**(gamma)
    

# for x in range(N):   
#     print("Mod_grad_mesh=", Mod_grad_mesh(x,N))
    
# Step size of each interval

def h(n,N):
    return Mod_grad_mesh(n+1,N)-Mod_grad_mesh(n,N)

# for N in NN:
#     for n in range(N):
#         print("step_size=", h(n,N))
    
def t(n,i,N):
    return Mod_grad_mesh(n,N)+tau_j(i)*h(n,N)

# for N in NN:
#     for n in range(N):
#         for i in range(m):
#             print("t_n,i=", t(n,i,N))


# Lagrange basis functions corresponding to collocation paramters

def Lj(x, j, tau_j):
    Lj = 1
    for k in range(m):
            if j != k:
                Lj *= (x - tau_j(k))/(tau_j(j) - tau_j(k))
    return Lj


# product of variabel coefficients and core functions

def PHI_Coeff_Matrix(x,n,i,N):
    sum = b_0(t(n, i, N))*phi_beta((Mod_grad_mesh(n, N)+x*h(n, N))/t(n, i, N))
    for k in range(nu):
        sum += b(k, t(n, i, N))*phi((Mod_grad_mesh(n,N)+x*h(n,N))/(t(n, i, N)), k)
    return sum

def a(i,j,n,N):
    integ_coeff_matrix = lambda x : h(n,N)*(1/(t(n, i, N)))*PHI_Coeff_Matrix(x,n,i,N)*Lj(x, j, tau_j)
    return quad(integ_coeff_matrix, 0 , tau_j(i))[0]

def PHI_Non_hom_Matrix(x,l,i,n,N):
    sum = b_0(t(n, i, N))*phi_beta((Mod_grad_mesh(l,N)+x*h(l,N))/(t(n, i, N)))
    for k in range(nu):
        sum += b(k, t(n, i, N))*phi((Mod_grad_mesh(l,N)+x*h(l,N))/(t(n, i, N)), k)
    return sum

def d(i,j,l,n,N):
    integ_Non_hom_Matrix = lambda x : (h(l,N)/(t(n, i, N)))*PHI_Non_hom_Matrix(x, l, i, n, N)*Lj(x, j, tau_j)
    return quad(integ_Non_hom_Matrix, 0, 1)[0]



# Code for system of linear equations



v_1024=[]
for n in range(N):
    A=np.zeros((m,m))
    for i in range(m):
        for j in range(m):
            if n==0:
                if i==j:
                    A[i,j]= meu - a(i,j,n,N)
                else:
                    A[i,j]= -a(i, j, n, N)
            else:
                for i in range(m):
                    for j in range(m):
                        if i==j:
                            A[i,j] = meu - a(i,j,n,N)
                        else:
                            A[i,j] = -a(i, j, n, N)
            

    
    B=np.zeros((m,1))
    for i in range(m):
        if n==0:
            B[i,0]=f(t(n, i, N))
        else:
            B[i,0]=f(t(n, i, N))
            for l in range(n):
                for j in range(m):
                    B[i,0] += d(i,j,l,n,N)*v_1024[l][j]
                    

    #print("B=", B)



    vn_1024=np.linalg.solve(A, B)
    vn_1024=vn_1024.flatten()
    v_1024.append(vn_1024)
        
        
    #print("vn=", vn1)
    #print(vn)

# solution of cordial integral equation for each sub interval

def v_approx_sol_IE_1024(x,n,N):
    sum = 0
    for j in range(m):
        sum += v_1024[n][j]*Lj((x-Mod_grad_mesh(n, N))/(h(n, N)), j, tau_j)
    return sum

#%%



def u_approx_SFDE_1024(x,n,N):
    if n==0:
        if Mod_grad_mesh(n,N) == x:
            return 0
        elif  Mod_grad_mesh(n, N) < x <= Mod_grad_mesh(n+1, N) :
            integrand_0_interval = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s, n, N)
            return quad(integrand_0_interval, Mod_grad_mesh(n, N), x)[0]
    if n > 0:
        if Mod_grad_mesh(n, N) == x :
            integrand_A = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s, k, N)
            sum = 0
            for k in range(n):
                sum += quad(integrand_A, Mod_grad_mesh(k, N), Mod_grad_mesh(k+1, N))[0]
            return sum
        elif Mod_grad_mesh(n,N) < x <= Mod_grad_mesh(n+1,N):
            integrandA = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s,k,N)
            integrandB = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s,n,N)
            sum1 = 0
            for k in range(n):
                sum1 += quad(integrandA, Mod_grad_mesh(k,N), Mod_grad_mesh(k+1,N))[0]
            
            integral = quad(integrandB, Mod_grad_mesh(n,N), x)[0]
            
            return sum1 + integral
    else:
        return None
    
#%%


# def u_approx_SFDE_1024(x,N):
#     if Mod_grad_mesh(N, N) == x :
#         integrand_A = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s, k, N)
#         sum = 0
#         for k in range(N):
#             sum += quad(integrand_A, Mod_grad_mesh(k, N), Mod_grad_mesh(k+1, N))[0]
#         return sum
#     elif Mod_grad_mesh(N,N) != x :
#         integrandA = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s,k,N)
#         integrandB = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE_1024(s,n,N)
#         sum1 = 0
#         for k in range(N):
#             sum1 += quad(integrandA, Mod_grad_mesh(k,N), Mod_grad_mesh(k+1,N))[0]
        
#         integral = quad(integrandB, Mod_grad_mesh(N,N), x)[0]
        
#         return sum1 + integral
#     else:
#         return None




#%%



                                                # NUMERICAL METHOD
                                                
                                                
MM=[2**(j) for j in range(2,8)]




# product of variabel coefficients and core functions

def PHI_Coeff_Matrix(x,n,i,M):
    sum = b_0(t(n, i, M))*phi_beta((Mod_grad_mesh(n, M)+x*h(n, M))/t(n, i, M))
    for k in range(nu):
        sum += b(k, t(n, i, M))*phi((Mod_grad_mesh(n,M)+x*h(n,M))/(t(n, i, M)), k)
    return sum

def a(i,j,n,M):
    integ_coeff_matrix = lambda x : h(n,M)*(1/(t(n, i, M)))*PHI_Coeff_Matrix(x,n,i,M)*Lj(x, j, tau_j)
    return quad(integ_coeff_matrix, 0 , tau_j(i))[0]

def PHI_Non_hom_Matrix(x,l,i,n,M):
    sum = b_0(t(n, i, M))*phi_beta((Mod_grad_mesh(l,M)+x*h(l,M))/(t(n, i, M)))
    for k in range(nu):
        sum += b(k, t(n, i, M))*phi((Mod_grad_mesh(l,M)+x*h(l,M))/(t(n, i, M)), k)
    return sum

def d(i,j,l,n,M):
    integ_Non_hom_Matrix = lambda x : (h(l,M)/(t(n, i, M)))*PHI_Non_hom_Matrix(x, l, i, n, M)*Lj(x, j, tau_j)
    return quad(integ_Non_hom_Matrix, 0, 1)[0]



# Code for system of linear equations

Max_of_Error=[]
for M in MM:
    v_M=[]
    for n in range(M):
        A=np.zeros((m,m))
        for i in range(m):
            for j in range(m):
                if n==0:
                    if i==j:
                        A[i,j]= meu - a(i,j,n,M)
                    else:
                        A[i,j]= -a(i, j, n, M)
                else:
                    for i in range(m):
                        for j in range(m):
                            if i==j:
                                A[i,j] = meu - a(i,j,n,M)
                            else:
                                A[i,j] = -a(i, j, n, M)
                
    
        
        B=np.zeros((m,1))
        for i in range(m):
            if n==0:
                B[i,0]=f(t(n, i, M))
            else:
                B[i,0]=f(t(n, i, M))
                for l in range(n):
                    for j in range(m):
                        B[i,0] += d(i,j,l,n,M)*v_M[l][j]
                        
    
        #print("B=", B)
    
    
    
        vn_n=np.linalg.solve(A, B)
        vn_n=vn_n.flatten()
        v_M.append(vn_n)
        
        
    #print("vn=", vn1)
    #print(vn)

    # solution of cordial integral equation for each sub interval
    
    def v_approx_sol_IE(x,n,M):
        sum = 0
        for j in range(m):
            sum += v_M[n][j]*Lj((x-Mod_grad_mesh(n, M))/(h(n, M)), j, tau_j)
        return sum
    
    
    
    def u_approx_SFDE(x,n,M):
        if n==0:
            if Mod_grad_mesh(n,M) == x:
                return 0
            elif  Mod_grad_mesh(n, M) < x <= Mod_grad_mesh(n+1, M) :
                integrand_0_interval = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, n, M)
                return quad(integrand_0_interval, Mod_grad_mesh(n, M), x)[0]
        if n > 0:
            if Mod_grad_mesh(n, M) == x :
                integrand_A = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, k, M)
                sum = 0
                for k in range(n):
                    sum += quad(integrand_A, Mod_grad_mesh(k, M), Mod_grad_mesh(k+1, M))[0]
                return sum
            elif Mod_grad_mesh(n,M) < x <= Mod_grad_mesh(n+1,M):
                integrandA = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,k,M)
                integrandB = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,n,M)
                sum1 = 0
                for k in range(n):
                    sum1 += quad(integrandA, Mod_grad_mesh(k,M), Mod_grad_mesh(k+1,M))[0]
                
                integral = quad(integrandB, Mod_grad_mesh(n,M), x)[0]
                
                return sum1 + integral
        else:
            return None
    
    
    def points(n,i,M):
        return Mod_grad_mesh(n, M) + (i/50)*h(n, M)
    
    # for n in range(M):
    #     for i in range(3):
    #         print(f"ref_points_{n,i,N}=", points(n,i,M))
    
    
    
    
    u_N = []
    for n in range(M):
        for i in range(51):
            value = u_approx_SFDE(points(n,i,M),n,M)
            if value is not None:
                u_N.append(value)
    
    # print('u_N=', u_N)
    
    u_ext = []
    for n in range(M):
        for i in range(51):
            for k in range(N):
                U_Ext = u_approx_SFDE_1024(points(n, i, M),k,N)
                if U_Ext is not None:
                    u_ext.append(U_Ext)
    
    # print('u_ext=', u_ext)
    
    error=[]
    for i in range(len(u_ext)):
        for j in range(len(u_N)):
            if i==j:
                error1 = u_ext[i]-u_N[j]
                error.append(error1)
        
    #print(error)
    
    E=max(abs(e) for e in error)
    
    Max_of_Error.append(E)
        
        
print("Max_of_Error=", Max_of_Error)






#%%

Ratio_of_Max_Error=[]
for i in range(len(Max_of_Error)-1):
    # Result_of_ratios = round(math.log(Max_of_Error[i]/Max_of_Error[i+1], 2),3)
    result_of_ratio_of_Error = round(math.log(Max_of_Error[i]/Max_of_Error[i+1],2),2)
    Ratio_of_Max_Error.append(result_of_ratio_of_Error)
    
sci_Nota_Max_of_Errors=[f'{i : .10e}' for i in Max_of_Error]
    
    
table=PrettyTable()
table.field_names=['N', 'Max_of_Errors', 'Ratio_of_Max_Errors']


max_lenth=max(len(MM), len(sci_Nota_Max_of_Errors), len(Ratio_of_Max_Error))
Ratio_of_Max_Error.insert(0, '-')

for i in range(max_lenth):
    table.add_row([MM[i], sci_Nota_Max_of_Errors[i], Ratio_of_Max_Error[i]])
    
latex_table = table.get_latex_string()
print(latex_table)

print(table)

#%%

# \begin{tabular}{ccc}
# N & Max_of_Errors & Ratio_of_Max_Errors \\
# 4 &  4.9808358958e-02 & - \\
# 8 &  7.6522302320e-03 & 2.7 \\
# 16 &  8.5187382397e-04 & 3.17 \\
# 32 &  3.0687697531e-04 & 1.47 \\
# 64 &  1.0646896353e-04 & 1.53 \\
# 128 &  3.0230834966e-05 & 1.82 \\
# \end{tabular}
# +-----+-------------------+---------------------+
# |  N  |   Max_of_Errors   | Ratio_of_Max_Errors |
# +-----+-------------------+---------------------+
# |  4  |  4.9808358958e-02 |          -          |
# |  8  |  7.6522302320e-03 |         2.7         |
# |  16 |  8.5187382397e-04 |         3.17        |
# |  32 |  3.0687697531e-04 |         1.47        |
# |  64 |  1.0646896353e-04 |         1.53        |
# | 128 |  3.0230834966e-05 |         1.82        |
# +-----+-------------------+---------------------+
























































