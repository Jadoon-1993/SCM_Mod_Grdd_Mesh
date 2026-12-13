# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 16:46:28 2025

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
gamma=1.2
NN=[2**(j) for j in range(2,9)]
m=4
T=1
beta=4/5
beta1=2/5
beta2=1/5
beta_n=[beta1,beta2]


# Degree/Power of Exact solution

Pow = 13/3

## Collocation Parameters

def tau_j(n):
    if n==0:
        return 0.25
    if n == 1:
        return 0.5
    if n == 2:
        return 0.75
    if n == 3:
        return 1



# No of terms on L.H.S

nu = len(beta_n)


# Exact Solution

def u(x):
    return x**(Pow)

# Variable coefficients

def b(k,t):
    if k == 0:
        return t**(9/2)+1/4
    if k == 1:
        return t**(14/3)-1/4
    
def b_0(t):
    return t**(19/4)+1/2

# Core function

def core(x):
    return x

def phi(x,k):
    return (1/math.gamma(beta-beta_n[k]))*(1-x)**(beta-beta_n[k]-1)*x**(-beta)

def phi_beta(x):
    phi_beta_integrand = lambda y : (1/math.gamma(beta))*core(y)*(y-x)**(beta-1)*x**(-beta)
    return quad(phi_beta_integrand, x, 1)[0]


# def phi_beta(x):
#     return (x**(-beta)*(1-x)**(beta))/(math.gamma(beta+1))-(x**(-beta)*(1-x)**(beta+1))/(math.gamma(beta+2))


# Non homogeneous term

def v(t):
    return ((math.gamma(Pow+1))/(math.gamma(Pow-beta+1)))*t**(Pow)


def V_beta(t):
    sum = 0
    for r in range(nu):
        sum += b(r, t)*((math.gamma(Pow+1))/(math.gamma(Pow-beta_n[r]+1)))*t**(Pow)
    return sum

def integral_term(t):
    integrand_integral_term = lambda x : b_0(t)*(phi_beta(x))*v(t*x)
    return quad(integrand_integral_term, 0 ,1)[0]

def f(x):
    return v(x)-V_beta(x)-integral_term(x)


# def f(x):
#     return ((math.gamma(16/3)/math.gamma(68/15))-b(0,x)*((math.gamma(16/3))/math.gamma(74/15))-b(1,x)*(math.gamma(16/3)/math.gamma(77/15))-b_0(x)*(3/19))*x**(13/3)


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


Max_of_Error=[]
for N in NN:
    v_n=[]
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
                        B[i,0] += d(i,j,l,n,N)*v_n[l][j]
                        
    
        #print("B=", B)
    
    
    
        vn1=np.linalg.solve(A, B)
        vn1=vn1.flatten()
        v_n.append(vn1)
            
            
        #print("vn=", vn1)
        #print(vn)
    
    # solution of cordial integral equation for each sub interval
    
    def v_approx_sol_IE(x,n,N):
        sum = 0
        for j in range(m):
            sum += v_n[n][j]*Lj((x-Mod_grad_mesh(n, N))/(h(n, N)), j, tau_j)
        return sum
    
    
    
    def u_approx_SFDE(x,n,N):
        if n==0:
            if Mod_grad_mesh(n,N) == x:
                return 0
            elif  Mod_grad_mesh(n, N) < x <= Mod_grad_mesh(n+1, N) :
                integrand_0_interval = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, n, N)
                return quad(integrand_0_interval, Mod_grad_mesh(n, N), x)[0]
        if n > 0:
            if Mod_grad_mesh(n, N) == x :
                integrand_A = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s, k, N)
                sum = 0
                for k in range(n):
                    sum += quad(integrand_A, Mod_grad_mesh(k, N), Mod_grad_mesh(k+1, N))[0]
                return sum
            elif Mod_grad_mesh(n,N) < x <= Mod_grad_mesh(n+1,N):
                integrandA = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,k,N)
                integrandB = lambda s : (1/math.gamma(beta))*(x-s)**(beta-1)*s**(-beta)*v_approx_sol_IE(s,n,N)
                sum1 = 0
                for k in range(n):
                    sum1 += quad(integrandA, Mod_grad_mesh(k,N), Mod_grad_mesh(k+1,N))[0]
                
                integral = quad(integrandB, Mod_grad_mesh(n,N), x)[0]
                
                return sum1 + integral
        else:
            return None
    
    
    
    def points(n,i,N):
        return Mod_grad_mesh(n, N) + (i/50)*h(n, N)
    
    # for n in range(N):
    #     for i in range(3):
    #         print(f"ref_points_{n,i,N}=", points(n,i,N))
    
    
    
    
    u_N = []
    for n in range(N):
        for i in range(51):
            value = u_approx_SFDE(points(n,i,N),n,N)
            if value is not None:
                u_N.append(value)
    
    # print('u_N=', u_N)
    
    u_ext = []
    for n in range(N):
        for i in range(51):
            U_Ext = u(points(n, i, N))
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

# Max_of_Error= [0.14519150386976132, 0.007748264770673474, 0.00038396291430320417, 1.892721045138046e-05, 9.332807247020014e-07, 4.453371671431228e-08]

#%%

Ratio_of_Max_Error=[]
for i in range(len(Max_of_Error)-1):
    # Result_of_ratios = round(math.log(Max_of_Error[i]/Max_of_Error[i+1], 2),3)
    result_of_ratio_of_Error = round(math.log(Max_of_Error[i]/Max_of_Error[i+1],2),2)
    Ratio_of_Max_Error.append(result_of_ratio_of_Error)
    
sci_Nota_Max_of_Errors=[f'{i : .10e}' for i in Max_of_Error]
    
    
table=PrettyTable()
table.field_names=['N', 'Max_of_Errors', 'Ratio_of_Max_Errors']


max_lenth=max(len(NN), len(sci_Nota_Max_of_Errors), len(Ratio_of_Max_Error))
Ratio_of_Max_Error.insert(0, '-')

for i in range(max_lenth):
    table.add_row([NN[i], sci_Nota_Max_of_Errors[i], Ratio_of_Max_Error[i]])
    
latex_table = table.get_latex_string()
print(latex_table)

print(table)

#%%



N & Max_of_Errors & Ratio_of_Max_Errors \\
4 & 0.0126 & 1.16 \\
8 & 0.0109 & 2.9 \\
16 & 0.00376 & 3.51 \\
32 & 0.00107 & 3.75 \\
64 & 0.000285 & None \\
\end{tabular}
+----+---------------+---------------------+
| N  | Max_of_Errors | Ratio_of_Max_Errors |
+----+---------------+---------------------+
| 4  |     0.0126    |         1.16        |
| 8  |     0.0109    |         2.9         |
| 16 |    0.00376    |         3.51        |
| 32 |    0.00107    |         3.75        |
| 64 |    0.000285   |         None        |
+----+---------------+---------------------+







#%%%
# Numerical Results

# \begin{tabular}{ccc}
# N & Max_of_Errors & Ratio_of_Max_Errors \\
# 4 &  1.4519150494e-01 & - \\
# 8 &  7.7482644243e-03 & 4.23 \\
# 16 &  3.8396288686e-04 & 4.33 \\
# 32 &  1.8927241470e-05 & 4.34 \\
# 64 &  9.3331570494e-07 & 4.34 \\
# 128 &  4.4568540747e-08 & 4.39 \\
# 256 &  2.3130468652e-09 & 4.27 \\
# \end{tabular}
# +-----+-------------------+---------------------+
# |  N  |   Max_of_Errors   | Ratio_of_Max_Errors |
# +-----+-------------------+---------------------+
# |  4  |  1.4519150494e-01 |          -          |
# |  8  |  7.7482644243e-03 |         4.23        |
# |  16 |  3.8396288686e-04 |         4.33        |
# |  32 |  1.8927241470e-05 |         4.34        |
# |  64 |  9.3331570494e-07 |         4.34        |
# | 128 |  4.4568540747e-08 |         4.39        |
# | 256 |  2.3130468652e-09 |         4.27        |
# +-----+-------------------+---------------------+