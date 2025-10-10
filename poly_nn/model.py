from typing import (
    List,
    Tuple
)
from abc import ABC, abstractmethod
from itertools import combinations
import numpy as np
import torch
from collections import deque
import os

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class MyActivation(torch.nn.Module):
    def __init__(self, actFun='relu') -> None:
        super(MyActivation, self).__init__()
        if actFun == "relu":
            self.actFun = torch.nn.ReLU()
        elif actFun == "relu_leaky":
            self.actFun = torch.nn.LeakyReLU()
        elif actFun == 'elu':
            self.actFun = torch.nn.ELU()
        elif actFun == 'silu':
            self.actFun = torch.nn.SiLU()
        elif actFun == 'selu':
            self.actFun = torch.nn.SELU()
        elif actFun == 'tanh':
            self.actFun = torch.nn.Tanh()
        elif actFun == 'iden':
            self.actFun = lambda x: x
        elif actFun == 'relu2':
            self.actFun = lambda x: torch.nn.functional.relu(x) ** 2
        elif actFun == 'relu3':
            self.actFun = lambda x: torch.nn.functional.relu(x) ** 3
        else:
            raise NotImplementedError(actFun)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.actFun(x)

class MyModel(torch.nn.Module):
    def __init__(self, dim,#coef, M,
                 layers_after_first:List[int],
                 activations:List[MyActivation],
                 last_bias=False,
                 spectral=False,
                 params={}) -> None:

        super().__init__()
        M, scale = 50, 0.07
        coef = torch.randn(dim, M).mul(scale)
        self.coef = torch.nn.Parameter(coef, requires_grad=False)
        layers = [2 * M] + layers_after_first
        self.mlp = MyMLP(layers,
                         activations=activations,
                         last_bias=last_bias,
                         spectral=spectral,
                         params=params)

    def forward(self, x:torch.Tensor): 
        h = torch.concat(
            [torch.sin(x @ self.coef), torch.cos(x @ self.coef)],
            dim=1
        )
        return self.mlp(h)


class MyMLP(torch.nn.Module):
    def __init__(
        self,
        layers:List[int],
        activations:List[MyActivation],
        last_bias=False,
        spectral=False,
        params = {}
        ) -> None:
        """
            layers: [1, 5, 5, 1]
        """
        super(MyMLP, self).__init__()
        assert len(layers) >= 3, len(layers)
        assert len(activations) == len(layers) - 1, (len(activations), len(layers))
        net = []
        layers_ = [i for i in layers]
        if spectral and params['sig_spectral'] > 0.:
            assert NotADirectoryError()
        lb = True
        for i in range(len(activations)):
            if i == len(activations):
                lb = last_bias
            net.append(
                torch.nn.Linear(layers_[i], layers_[i+1], bias=lb),
            )
            net.append(activations[i])
        self.net = torch.nn.Sequential(*net)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def train_regression(self,
        x:torch.Tensor,
        y:torch.Tensor,
        opt:torch.optim.Optimizer
        ) -> float:
        """
            train one batch data
        """
        loss_func = torch.nn.MSELoss()
        y_ = self.forward(x)
        assert y_.shape == y.shape, (y_.shape, y.shape)
        loss = loss_func(y_, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

class BaseAdditive(ABC, torch.nn.Module):
    def __init__(self,
        dim,
        layers_after_first:List[int],
        activations:List[MyActivation],
        last_bias=False,
        spectral=False,
        params = {},
        ) -> None:
        super().__init__()
        self.dim = dim
        self.weights_1st_order = torch.nn.Parameter(torch.ones(dim, 1) / dim)

        self.dim_pairs:torch.Tensor = None
        self._set_dim_pairs()
        self.weights_2nd_order = torch.nn.Parameter(torch.zeros(self.dim_pairs.shape[0], 1))

        if params['final_bias'] == 1:
            self.final_bias = torch.nn.Parameter(torch.zeros(1))
        elif params['final_bias'] == 0:
            self.final_bias = torch.zeros(1).requires_grad_(False).to(device)
        else:
            raise NotImplementedError(params['final_bias'])

        self.models_1st_order:torch.nn.ModuleList = []
        self.set_models(layers_after_first, activations, last_bias, spectral, params)

    @abstractmethod
    def _set_dim_pairs(self):
        pass

    @abstractmethod
    def set_models(self):
        pass


    def getTermWeights(self):
        return [self.weights_1st_order, self.weights_2nd_order, self.final_bias]

    def get_shape_functions_1st_order(self,
        x:torch.Tensor
        ) -> torch.Tensor:
        assert x.shape[1] == self.dim, (x.shape[1], self.dim)
        y = []
        #y = torch.zeros(x.shape[0], len(self.models_1st_order), device=device)
        #y = [self.models_1st_order[i](x[:, i:i+1]) for i in range(len(self.models_1st_order))]
        #print(y[0].shape)
        for i in range(len(self.models_1st_order)):
            #y[:, i:i+1] = self.models_1st_order[i](x[:, i:i+1])
            y.append(self.models_1st_order[i](x[:, i:i+1]))
            #print(len(y))
            #print(y[0].shape)
        y = torch.concat(y, axis=1)
        assert y.shape[1] == self.dim
        return y

    def get_prediction_1st_order(self,
        shape_functions_1st_order:torch.Tensor
        ) -> torch.Tensor:
        assert shape_functions_1st_order.shape[1] == self.weights_1st_order.shape[0]
        assert self.weights_1st_order.ndim == 2
        y = shape_functions_1st_order @ self.weights_1st_order + self.final_bias
        assert y.shape[1] == 1
        return y

    @abstractmethod
    def get_shape_functions_2nd_order(self,
        x:torch.Tensor
        ) -> torch.Tensor:
        pass

    def get_prediction_2nd_order(self,
        shape_functions_2nd_order:torch.Tensor
        ) -> torch.Tensor:
        assert self.weights_2nd_order.ndim == 2
        out = shape_functions_2nd_order @ self.weights_2nd_order
        assert out.shape[1] == 1
        return out

    @abstractmethod
    def forward(self,
        x:torch.Tensor
        ) -> torch.Tensor:
        pass

    def make_grad_zero(self, model) -> None:
        for param in model:
            if param.grad is not None:
                param.grad.data.zero_()

    def train_end_to_end(self,
        x:torch.Tensor,
        y:torch.Tensor,
        opt:torch.optim.Optimizer,
        **kwargs
        ) -> Tuple[float, float, float]:
        for param in self.models_1st_order.parameters():
            param.requires_grad = True
        self.weights_1st_order.requires_grad = True
        self.weights_2nd_order.requires_grad = True

        y_, _, _ = self.forward(x)
        assert y.shape == y_.shape, (y.shape, y_.shape)

        loss_pred = (y_ - y).pow(2).mean()
        loss = loss_pred
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss_pred.item()


class PolynomialHigherOrder(BaseAdditive):
    def __init__(self,
        dim,
        layers_after_first:List[int],
        activations:List[MyActivation],
        last_bias=False,
        spectral=False,
        params = {},
        ) -> None:
        super().__init__(
            dim,layers_after_first,activations,last_bias, spectral, params
        )

    def _set_dim_pairs(self):
        self.dim_pairs = list(combinations(range(self.dim), 2))
        self.dim_pairs = self.dim_pairs + [[i, i] for i in range(self.dim)]
        self.dim_pairs = torch.tensor(self.dim_pairs, dtype=int).contiguous()

    def set_models(self,
        layers_after_first:List[int],
        activations:List[MyActivation],
        last_bias=False,
        spectral=False,
        params = {},
        ) -> None:
        models= []
        #M, scale = 50, 0.07
        #self.coef = [torch.randn(1, M).mul(scale).requires_grad_(False).to(device) for _ in range(self.dim)]
        for i in range(self.dim):
            models.append(
                    MyMLP(#self.coef[i], M,
                        layers=[1] + layers_after_first,
                        activations=activations,
                        last_bias=last_bias,
                        spectral=spectral,
                        params=params
                        )
            )
        self.models_1st_order = torch.nn.ModuleList(models)

    def get_shape_functions_2nd_order(self,
        shape_functions_1st_order:torch.Tensor
        ) -> torch.Tensor:
        assert shape_functions_1st_order.shape[1] == self.dim, (shape_functions_1st_order.shape, self.dim)
        out = shape_functions_1st_order[:, self.dim_pairs]
        out = out[:, :, 0] * out[:, :, 1]
        assert out.shape[1] == self.dim_pairs.shape[0], (out.shape, self.dim_pairs.shape[0])
        return out

    def forward(self,
        x:torch.Tensor
        ) -> torch.Tensor:
        assert x.shape[1] == self.dim, (x.shape[1], self.dim)
        shape_fun1 = self.get_shape_functions_1st_order(x)
        #shape_fun2 = self.get_shape_functions_2nd_order(shape_fun1)
        out = self.get_prediction_1st_order(shape_fun1) #+ self.get_prediction_2nd_order(shape_fun2)
        return out, shape_fun1#, shape_fun2

class EncoderNAM(torch.nn.Module):

    def __init__(self, in_dim, enc_dim, out_dim, mlp_layers, activation="tanh", decay=1) -> None:
        super().__init__()
        self.enc_dim = enc_dim
        self.in_dim = in_dim

        # Use the provided mlp_layers directly
        hidden_layers = mlp_layers[:-1]  # All layers except the last output layer
        
        # Add output dimension (always 1 for EncoderNAM since it outputs single values)
        hidden_layers.append(1)
        act_list = [activation] * (len(hidden_layers) - 1) + ["iden"]

        activations = [MyActivation(i) for i in act_list]

        # Assuming lin_enc=True: use linear encoding
        if enc_dim > in_dim:
            self.blk1 = torch.nn.Linear(in_dim, enc_dim - in_dim)
        else:  
            self.blk1 = None

        self.blk2 = torch.nn.ModuleList([PolynomialHigherOrder(dim=enc_dim,
                                         layers_after_first=hidden_layers,
                                         activations=activations,
                                         params={'sig_spectral': 0., 'final_bias': 0}) for i in range(out_dim)])
    
    def encode(self, x):
        # Assuming lin_enc=True: use linear encoding
        if self.enc_dim == self.in_dim:
            return x
        else:
            augmented_features = self.blk1(x)
        
        return torch.cat((x, augmented_features), dim=1)


    def forward(self, x):
        h = x
        if self.enc_dim > self.in_dim:
            h = self.encode(x)
        out_list = []
        for nam in self.blk2:
            out_list.append(nam(h)[0])
        
        return torch.cat(out_list, dim=1)
    
class MembraneNAM(torch.nn.Module):

    def __init__(self, in_dim, enc_dim, out_dim, mlp_layers, activation="tanh", decay=1) -> None:
        super().__init__()

        self.model_x = EncoderNAM(in_dim, enc_dim, 1, mlp_layers=mlp_layers,
                       activation=activation, decay=decay)
        
        self.model_y = EncoderNAM(in_dim, enc_dim, 1, mlp_layers=mlp_layers,
                       activation=activation, decay=decay)
        

    def forward(self, x):

        out1 = self.model_x(x)
        out2 = self.model_y(x)

        return torch.cat((out1, out2), dim=1)
    
    
class PolyModel(torch.nn.Module):

    def __init__(self, order=11, coef_x=None, coef_y=None) -> None:
        super().__init__()
        self.order = order
        self.num_terms = (order + 1) * (order + 2) // 2  # Number of polynomial terms for 2D polynomial
        self.coef_x = torch.nn.Parameter(torch.zeros((self.num_terms, 1)))
        self.coef_y = torch.nn.Parameter(torch.zeros((self.num_terms, 1)))
        self.init_coef(coef_x=coef_x, coef_y=coef_y)

    def init_coef(self, coef_x=None, coef_y=None):
        if coef_x is not None and coef_y is not None:
            # Load provided coefficients
            self.coef_x = torch.nn.Parameter(torch.tensor(coef_x, dtype=torch.float))
            self.coef_y = torch.nn.Parameter(torch.tensor(coef_y, dtype=torch.float))
        else:
            # Use Xavier normal initialization as default
            torch.nn.init.xavier_normal_(self.coef_x)
            torch.nn.init.xavier_normal_(self.coef_y)
    
    def get_poly_terms(self, x):
        feature = torch.zeros((x.shape[0], self.num_terms), device=x.device)
        idx = 0
        for i in range(self.order + 1):
            for j in range(i + 1):
                feature[:, idx] = x[:, 0] ** (i - j) * x[:, 1] ** j
                idx += 1
        
        return feature
    
    def forward(self, x):
        feature = self.get_poly_terms(x)
        ux = feature @ self.coef_x
        uy = feature @ self.coef_y
        return torch.cat((ux, uy), dim=1)
    
    def partial_forward(self, x, xterms=None, yterms=None):
        if xterms is None:
            xterms = torch.tensor(range(self.num_terms), dtype=torch.int)
        if yterms is None:
            yterms = torch.tensor(range(self.num_terms), dtype=torch.int)
        feature = self.get_poly_terms(x)
        ux = feature[:, xterms] @ self.coef_x[xterms]
        uy = feature[:, yterms] @ self.coef_y[yterms]
        return torch.cat((ux, uy), dim=1)
    
    def omit_x(self, thres):
        coef_x_omit = self.coef_x.cpu().detach().numpy()
        idx_x_omit = np.where(np.abs(coef_x_omit) < thres)
        coef_x_omit[idx_x_omit] = 0
        self.coef_x = torch.nn.Parameter(torch.tensor(coef_x_omit, dtype=torch.float))
    
    def omit_y(self, thres):
        coef_y_omit = self.coef_y.cpu().detach().numpy()
        idx_y_omit = np.where(np.abs(coef_y_omit) < thres)
        coef_y_omit[idx_y_omit] = 0
        self.coef_y = torch.nn.Parameter(torch.tensor(coef_y_omit, dtype=torch.float))

# class MembraneNAMLarge(torch.nn.Module):

#     def __init__(self, in_dim, enc_dim, out_dim, mlp_layers, activation="tanh", decay=1) -> None:
#         super().__init__()

#         self.model_x = EncoderNAM(in_dim, enc_dim, 1, mlp_layers=mlp_layers,
#                        activation=activation, decay=decay)
        
#         self.model_y = EncoderNAM(in_dim, enc_dim, 1, mlp_layers=mlp_layers,
#                        activation=activation, decay=decay)
        
#         self.model_p = EncoderNAM(in_dim, 18, 1, mlp_layers=mlp_layers,
#                        activation=activation, decay=decay)

#     def forward(self, x):

#         out1 = self.model_x(x)
#         out2 = self.model_y(x)

#         out3 = self.model_p(x)

#         return torch.cat((out1, out2, out3), dim=1)
    
# class PolyModelLarge(torch.nn.Module):

#     def __init__(self, init_type="random", order=11) -> None:
#         super().__init__()
#         self.order = order
#         self.num_terms = (order + 1) * (order + 2) // 2
#         self.coef_x = torch.nn.Parameter(torch.zeros((self.num_terms, 1)))
#         self.coef_y = torch.nn.Parameter(torch.zeros((self.num_terms, 1)))
#         self.coef_p = torch.nn.Parameter(torch.zeros((self.num_terms, 1)))
#         self.init_coef(init_type=init_type)

#     def init_coef(self, init_type="random"):
#         if init_type == "random":
#             torch.nn.init.xavier_normal_(self.coef_x)
#             torch.nn.init.xavier_normal_(self.coef_y)
#         elif init_type == "fit":
#             print(os.getcwd())
#             coef_x = np.loadtxt("./fem_solutions/membrane/finite/coef_x.txt").reshape((-1, 1))
#             coef_y = np.loadtxt("./fem_solutions/membrane/finite/coef_y.txt").reshape((-1, 1))
#             self.coef_x = torch.nn.Parameter(torch.tensor(coef_x, dtype=torch.float))
#             self.coef_y = torch.nn.Parameter(torch.tensor(coef_y, dtype=torch.float))
#         else:
#             raise NotImplementedError
    
#     def get_poly_terms(self, x):
#         feature = torch.zeros((x.shape[0], self.num_terms), device=x.device)
#         idx = 0
#         for i in range(self.order + 1):
#             for j in range(i + 1):
#                 feature[:, idx] = x[:, 0] ** (i - j) * x[:, 1] ** j
#                 idx += 1
        
#         return feature
    
#     def forward(self, x):
#         feature = self.get_poly_terms(x)
#         ux = feature @ self.coef_x
#         uy = feature @ self.coef_y
#         p = feature @ self.coef_p
#         return torch.cat((ux, uy, p), dim=1)
    
#     def partial_forward(self, x, xterms=None, yterms=None):
#         if xterms is None:
#             xterms = torch.tensor(range(self.num_terms), dtype=torch.int)
#         if yterms is None:
#             yterms = torch.tensor(range(self.num_terms), dtype=torch.int)
#         feature = self.get_poly_terms(x)
#         ux = feature[:, xterms] @ self.coef_x[xterms]
#         uy = feature[:, yterms] @ self.coef_y[yterms]
#         return torch.cat((ux, uy), dim=1)
    
#     def omit_x(self, thres):
#         coef_x_omit = self.coef_x.cpu().detach().numpy()
#         idx_x_omit = np.where(np.abs(coef_x_omit) < thres)
#         coef_x_omit[idx_x_omit] = 0
#         self.coef_x = torch.nn.Parameter(torch.tensor(coef_x_omit, dtype=torch.float))
    
#     def omit_y(self, thres):
#         coef_y_omit = self.coef_y.cpu().detach().numpy()
#         idx_y_omit = np.where(np.abs(coef_y_omit) < thres)
#         coef_y_omit[idx_y_omit] = 0
#         self.coef_y = torch.nn.Parameter(torch.tensor(coef_y_omit, dtype=torch.float))

#     def omit_p(self, thres):
#         coef_p_omit = self.coef_p.cpu().detach().numpy()
#         idx_p_omit = np.where(np.abs(coef_p_omit) < thres)
#         coef_p_omit[idx_p_omit] = 0
#         self.coef_y = torch.nn.Parameter(torch.tensor(coef_p_omit, dtype=torch.float))