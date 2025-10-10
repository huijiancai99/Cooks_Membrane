from torch.autograd import grad
import torch
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft
# from scipy import signal  # Commented out as not currently used
import os, sys

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class MySet(torch.utils.data.Dataset):

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):

        X = self.X[index, :]
        y = self.y[index, :]

        return X, y


def cyl2car(x):
    car_x = x[:, 0] * torch.cos(x[:, 1])
    car_y = x[:, 0] * torch.sin(x[:, 1])
    return torch.stack((car_x, car_y), dim=1)

def car2cyl(x):
    r = torch.norm(x, dim=1)
    theta = torch.atan(x[:, 1] / x[:, 0])
    return torch.stack((r, theta), dim=1)

def scalar_to_mat(x):
    out = torch.ones([x.shape[0], 2, 2], device=device)
    out[:, 0, 0] = x
    out[:, 0, 1] = x
    out[:, 1, 0] = x
    out[:, 1, 1] = x
    return out

def materials(eps, large=False, p=None):
    # TODO: different materials
    if large == False:
        E = 1.
        nu = 1. / 3.
        lambda_ = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))

        C = torch.tensor([[lambda_ + 2 * mu, lambda_, 0],
                          [lambda_, lambda_ + 2 * mu, 0],
                          [0, 0, mu]], dtype=torch.float).to(device)
        # tr = eps[:, 0, 0] + eps[:, 1, 1]
        # vol = torch.zeros(eps.shape, device=device)

        # vol[:, 0, 0] = tr
        # vol[:, 1, 1] = tr
        # sig = lambda_ * vol + 2 * mu * eps
        sig = eps @ C
        return sig
    else:
        C1 = 0.1
        D1 = 2.5e-4
        iden = torch.eye(2, device=device)
        F = eps + iden
        C =  F.transpose(1, 2) @ F
        I1 = scalar_to_mat(C[:, 0, 0] + C[:, 1, 1])
        J = scalar_to_mat(torch.det(F))
        C_inv = torch.inverse(C)
        F_inv = torch.inverse(F)
        # S = 2 * C1 * (-I1 * C_inv / 3 + iden) * J ** (-2 / 3) + \
        #     1 / D1 * J * (J - 1) * C_inv
        
        # print(scalar_to_mat(J * (J - 1)) * C_inv)
        # print(F.shape)
        # print(p.shape)
        P =  2 * C1 * F + scalar_to_mat(p) * J * F_inv.transpose(1, 2)
        # P =  2 * C1 * J ** (-2 / 3) * (F - F_inv.transpose(1, 2) * I1 / 3) + scalar_to_mat(p) * J * F_inv.transpose(1, 2) #+ \
             #2 * J * (J - 1) * F_inv / D1
            #F @ S
        # print(P[-1])
        # print((2 * J * (J - 1) * F_inv / D1)[-1])
        # print((J * F_inv.transpose(1, 2))[-1])
        return P

def voigt3D(x):
    x_voigt3d = torch.zeros((x.shape[0], 6), device=device)
    x_voigt3d[:, 0] = x[:, 0]
    x_voigt3d[:, 1] = x[:, 1]
    x_voigt3d[:, 3] = x[:, 2]
    return x_voigt3d

def tr_voigt(x):
    return x[:, 0:1] + x[:, 1:2] + x[:, 2:3]

def dev_voigt(x):
    I = torch.tensor([1., 1., 1., 0., 0., 0.], device=device)
    return x - tr_voigt(x) * I / 3


def div_car(sig, x):
    tmp = torch.ones(x.shape[0], device=device)
    d_sig_xx = grad(sig[:, 0], x, tmp, create_graph=True)[0]
    d_sig_xy = grad(sig[:, 2], x, tmp, create_graph=True)[0]
    d_sig_yy = grad(sig[:, 1], x, tmp, create_graph=True)[0]
    div_x = d_sig_xx[:, 0] + d_sig_xy[:, 1]
    div_y = d_sig_xy[:, 0] + d_sig_yy[:, 1]
    return torch.stack((div_x, div_y), dim=1)

def div(sig, x):
    # Always use Cartesian coordinate system
    return div_car(sig, x)

def BLM_car(x, sig, rho_b):
    return div_car(sig, x) + rho_b

def div_large(x, sig):
    tmp = torch.ones(x.shape[0], device=device)
    d_P_xx = grad(sig[:, 0, 0], x, tmp, create_graph=True)[0]
    d_P_xy = grad(sig[:, 0, 1], x, tmp, create_graph=True)[0]
    d_P_yx = grad(sig[:, 1, 0], x, tmp, create_graph=True)[0]
    d_P_yy = grad(sig[:, 1, 1], x, tmp, create_graph=True)[0]
    div_x = d_P_xx[:, 0] + d_P_xy[:, 1]
    div_y = d_P_yx[:, 0] + d_P_yy[:, 1]
    return torch.stack((div_x, div_y), dim=1)

def BLM(x, sig, rho_b=torch.tensor([0., 0.], device=device), large=False):
    # Always use Cartesian coordinate system, but preserve large parameter
    if large == False:
        return BLM_car(x, sig, rho_b)
    elif large:
        return div_large(x, sig)
    else:
        raise NotImplementedError

def compatibility(x, eps):
    tmp = torch.ones(x.shape[0], device=device)
    eps_xx, eps_yy, gamma_xy = eps[:, 0], eps[:, 1], eps[:,2]
    eps_xx_y = grad(eps_xx, x, tmp, create_graph=True)[0][:, 1]
    eps_xx_yy = grad(eps_xx_y, x, tmp, create_graph=True)[0][:, 1]
    gamma_xy_x = grad(gamma_xy, x, tmp, create_graph=True)[0][:, 0]
    gamma_xy_xy = grad(gamma_xy_x, x, tmp, create_graph=True)[0][:, 1]
    eps_yy_x = grad(eps_yy, x, tmp, create_graph=True)[0][:, 0]
    eps_yy_xx = grad(eps_yy_x, x, tmp, create_graph=True)[0][:, 0]
    return eps_xx_yy - gamma_xy_xy + eps_yy_xx

# def fft_reconstruct(y, length=None):
#     N = len(y)
#     f = fft(y)
#     a, b = np.real(f), -np.imag(f)
#     """
#     i = np.linspace(0, N - 1, N).astype(int)
#     j = np.linspace(0, N - 1, N).astype(int)
#     ii, jj = np.meshgrid(i, j)
#     theta = 2 * np.pi * ii * jj / N


#     basis_cos = np.cos(theta)
#     basis_sin = np.sin(theta)

#     y_reconstruct = (basis_cos @ a + basis_sin @ b) / N
#     """
#     k = np.array([2 * np.pi * n for n in range(N)])
#     #basis_cos = [lambda x: a[i] * np.cos(k[i] * x) for i in range(N)]
#     #basis_sin = [lambda x: b[i] * np.sin(k[i] * x) for i in range(N)]
#     # filtered = signal.sosfilt(sos, sig)
#     def y_reconstruct(x):
#         ratio = (x.shape[0] - 1) / (N - 1)
#         kk, xx = np.meshgrid(k, x)
#         theta = xx * kk / (x[1] * ratio * N)
#         # print(theta)
#         basis_cos = np.cos(theta)
#         basis_sin = np.sin(theta)
#         # print(basis_cos)
#         # print(basis_sin)
#         # print(a)
#         # print(b)
#         result = (basis_cos @ a + basis_sin @ b) / N#x.shape[0]
#         """
#         result += a[i] * basis_cos[i](np.arange(0, 8)) + b[i] * basis_sin[i](np.arange(0, 8))
#         print(a[i] * basis_cos[i](x / length), b[i] * basis_sin[i](x / length))
#         """
#         """
#         i = np.linspace(0, N - 1, N).astype(int)
#         j = np.linspace(0, N - 1, N).astype(int)
#         ii, jj = np.meshgrid(i, j)
#         theta = 2 * np.pi * ii * jj / N

#         print(i, j)
#         print(x, k / (np.pi * 2))


#         basis_cos = np.cos(theta)
#         basis_sin = np.sin(theta)

#         result = (basis_cos @ a + basis_sin @ b) / N
#         """
#         return result


#     return y_reconstruct

def dcoord_dx(coord, vertices):
    xi = coord[:, 0]
    eta = coord[:, 1]
    dN_dxi = np.stack([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)], axis=1) / 4
    dN_deta = np.stack([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi], axis=1) / 4
    dN_dcoord = np.stack((dN_dxi, dN_deta), axis=1)
    #print(dN_dcoord)
    vtx_bcd = np.broadcast_to(vertices, (coord.shape[0], 4, 2)) 
    #print(vtx_bcd)
    dx_dcoord = dN_dcoord @ vtx_bcd
    #print(dx_dcoord)
    return np.linalg.inv(dx_dcoord) 

def wrapped_mkdir(path):
    if not os.path.exists(path):
        os.mkdir(path)


# def gauss_quadrature(f, interval, n=2):
#     a, b = interval[0], interval[1]

#     xi_list = [[0],
#                [-1 / np.sqrt(3), 1 / np.sqrt(3)],
#                [-np.sqrt(3 / 5), 0, np.sqrt(3 / 5)],
#                [-np.sqrt(3 / 7 + 2 / 7 * np.sqrt(6 / 5)), -np.sqrt(3 / 7 - 2 / 7 * np.sqrt(6 / 5)),
#                 np.sqrt(3 / 7 - 2 / 7 * np.sqrt(6 / 5)), np.sqrt(3 / 7 + 2 / 7 * np.sqrt(6 / 5))],
#                [-np.sqrt(5 + 2 * np.sqrt(10 / 7)) / 3, -np.sqrt(5 - 2 * np.sqrt(10 / 7)) / 3, 0, 
#                 np.sqrt(5 - 2 * np.sqrt(10 / 7)) / 3, np.sqrt(5 + 2 * np.sqrt(10 / 7)) / 3]]
    
#     xi_list = [torch.tensor(xi, dtype=torch.float, device=device) for xi in xi_list]
    
#     w_list = [[2],
#               [1, 1],
#               [5 / 9, 8 / 9, 5 / 9],
#               [(18 - np.sqrt(30)) / 36, (18 + np.sqrt(30)) / 36, (18 + np.sqrt(30)) / 36, (18 - np.sqrt(30)) / 36],
#               [(322 - 13 * np.sqrt(70)) / 900, (322 + 13 * np.sqrt(70)) / 900, 128 / 225,
#                (322 + 13 * np.sqrt(70)) / 900, (322 - 13 * np.sqrt(70)) / 900]]
    
#     w_list = [torch.tensor(w, dtype=torch.float, device=device) for w in w_list]

#     dxdxi = (b - a) / 2
    
#     xi = xi_list[n - 1]
#     w = w_list[n - 1]
#     f_val = f((b - a) / 2 * xi + (b + a) / 2)
#     integral = w @ f_val * dxdxi
#     return integral