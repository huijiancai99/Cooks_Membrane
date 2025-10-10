import sys
sys.path.append("../../")
import numpy as np
import torch
from torch.nn import Sequential, Linear
from poly_nn.model import (
    MyActivation,
    MembraneNAM,
    PolyModel,
)
from poly_nn.utils import *
import matplotlib.pyplot as plt
import torch.nn.functional as F
from train.train_large import get_eps_preds
from kan import KAN

device = ("cuda:0" if torch.cuda.is_available() else "cpu")

class Membrane():

    def __init__(self, config, stage_config, **kwargs):
        # Parse common config parameters
        self.model_type = config["model"]
        self.name = config["name"]
        
        # Parse common stage-specific parameters
        self.lr = stage_config["lr"]
        self.n_iter = stage_config["n_iter"]
        self.w = stage_config["w"]
        self.split_ratio = stage_config.get("split_ratio", 0.8)
        
        # Parse common architecture parameters
        architecture = config["architecture"]
        layers = architecture.get("layers", None)
        
        # Default parameters
        self.N = kwargs.get("N", 4096)
        self.N_bc = kwargs.get("N_bc", 64)
        
        self.new_training_set()
        self.x_col_val_original, self.x_col_val, self.p_val = self.sample_collocation_points()
        self.read_fem_solutions()

        # Model-specific initialization
        if self.model_type == 'hydra':
            # Hydra-specific parameters
            act = architecture.get("act", "tanh")
            proj_dim = architecture.get("proj_dim", 2)
            self.model = MembraneNAM(self.x_col.shape[1], proj_dim + 2, 2, mlp_layers=layers, activation=act)
            self.model.to(device)

        elif self.model_type == 'mlp':
            # MLP-specific parameters
            act = architecture.get("act", "tanh")
            activation = MyActivation(act)
            
            # Build MLP architecture dynamically from layers
            mlp_layers = []
            input_dim = self.x_col.shape[1]
            
            for i, layer_size in enumerate(layers):
                if i == 0:
                    mlp_layers.append(Linear(input_dim, layer_size))
                else:
                    mlp_layers.append(Linear(layers[i-1], layer_size))
                
                # Add activation except for the last layer
                if i < len(layers) - 1:
                    mlp_layers.append(activation)
            
            self.model = Sequential(*mlp_layers)
            self.model.to(device)
        
        elif self.model_type == 'poly_hydra':
            # Get parameters from architecture config
            order = architecture.get("order", 11)
            reconstructed_coef = stage_config.get("reconstructed_coef")
            
            if reconstructed_coef is None:
                raise ValueError("reconstructed_coef must be specified for poly_hydra model type")
            
            # Load coefficients from pretrained hydra model
            polyfit_degree = order - 2
            coeff_dir = f"./model_output/{reconstructed_coef}/polyfit_deg{polyfit_degree}"
            
            coef_x = np.load(f"{coeff_dir}/reconstructed_coefs_x.npy").reshape((-1, 1))
            coef_y = np.load(f"{coeff_dir}/reconstructed_coefs_y.npy").reshape((-1, 1))
            
            self.model = PolyModel(order=order, coef_x=coef_x, coef_y=coef_y)
            self.model.to(device)
        
        elif self.model_type == 'poly_random':
            order = architecture.get("order", 11)
            self.model = PolyModel(order=order)
            self.model.to(device)
        
        elif self.model_type == 'kan':
            # KAN-specific parameters
            grid = architecture.get("grid", 3)
            k = architecture.get("k", 3)
            self.model = KAN(layers, grid=grid, k=k, device=device)
            self.model.to(device)

        self.loss_history = []

    def new_training_set(self):
        self.sample_points()
        self.dbc_labels = self.make_dbc_labels(lambda x: torch.zeros(x.shape).to(device))
        self.nbc_labels = self.make_nbc_labels(neumann_shear)
        self.n_nbc = self.compute_surface_normal()

    def sample_collocation_points(self):
        """Sample collocation points in the domain interior for physics loss."""
        lower_left = np.array([0., 0.])
        upper_right = np.array([48, 60])
        
        lower_bc = lambda x: 11. * x / 12.
        upper_bc = lambda x: x / 3. + 44

        # Always use large deformation logic - load from FEM solutions
        x_path = "./fem_solutions/membrane/finite/coords_quad_200_subs.txt"
        p_path = "./fem_solutions/membrane/finite/p_200.txt"
        x_fem = np.loadtxt(x_path)[:, :2]
        p_fem = np.loadtxt(p_path)
        
        # Random sampling for collocation points
        idx = np.arange(x_fem.shape[0])
        np.random.shuffle(idx)
        x_col_original = torch.tensor(x_fem[idx[:self.N]], dtype=torch.float, device=device, requires_grad=True)
        p = torch.tensor(p_fem[idx[:self.N]], dtype=torch.float, device=device)
        x_col_transformed = self.x_transform(x_col_original, tensor=1)
        
        return x_col_original, x_col_transformed, p

    def sample_boundary_points(self):
        """Sample boundary points for Dirichlet and Neumann boundary conditions."""
        lower_left = np.array([0., 0.])
        lower_right = np.array([48, 44])
        upper_right = np.array([48, 60])
        upper_left = np.array([0., 44])
        
        lower_bc = lambda x: 11. * x / 12.
        upper_bc = lambda x: x / 3. + 44

        # dirichlet points:
        di_y = np.random.uniform(lower_left[1], upper_left[1], self.N_bc)
        x_d = np.stack((np.zeros(di_y.shape), di_y), axis=1)

        # Load FEM data for Neumann boundary conditions
        x_path = "./fem_solutions/membrane/finite/coords_quad_200_subs.txt"
        p_path = "./fem_solutions/membrane/finite/p_200.txt"
        x_fem = np.loadtxt(x_path)[:, :2]
        p_fem = np.loadtxt(p_path)
        
        # Get Neumann boundary points from FEM data
        idx_n = np.where(x_fem[:, 0] == 48)[0]
        np.random.shuffle(idx_n)
        x_n_fem = x_fem[idx_n][:self.N_bc]
        p_n = torch.tensor(p_fem[idx_n][:self.N_bc], dtype=torch.float, device=device)
        np.random.shuffle(x_n_fem)
        
        x_d_original = [torch.tensor(x_d, dtype=torch.float, requires_grad=True, device=device)]
        x_n_original = [torch.tensor(x_n_fem[:self.N_bc], device=device, dtype=torch.float, requires_grad=True)]

        x_d_transformed = [self.x_transform(x, tensor=1) for x in x_d_original]
        x_n_transformed = [self.x_transform(x, tensor=1) for x in x_n_original]
        
        return x_d_original, x_n_original, x_d_transformed, x_n_transformed, p_n

    def sample_points(self):
        """Sample both collocation and boundary points."""
        self.x_col_original, self.x_col, self.p = self.sample_collocation_points()
        self.x_d_original, self.x_n_original, self.x_d, self.x_n, self.p_n = self.sample_boundary_points()
        
        # Store additional FEM data for large deformation
        x_path = "./fem_solutions/membrane/finite/coords_quad_200_subs.txt"
        p_path = "./fem_solutions/membrane/finite/p_200.txt"
        x_fem = np.loadtxt(x_path)[:, :2]
        p_fem = np.loadtxt(p_path)
        self.p_fem = torch.tensor(p_fem, dtype=torch.float, device=device)
        print(self.p.shape)
        self.x_n = [self.x_transform(x, tensor=1) for x in self.x_n_original]

    def compute_surface_normal(self):
        """Compute surface normal vectors for boundary conditions."""
        n1 = torch.tensor([1, 0], dtype=torch.float, device=device)

        n2 = torch.tensor([-1, 3], dtype=torch.float, device=device)
        n2 = F.normalize(n2, dim=0)

        n3 = torch.tensor([11, -12], dtype=torch.float, device=device)
        n3 = F.normalize(n3, dim=0)

        return [n1]#, n2, n3]

    def make_nbc_labels(self, nbc_fn):
        """Create Neumann boundary condition labels."""
        nbc1 = nbc_fn(self.x_n[0].detach())
        # nbc2 = torch.zeros(self.x_n[1].shape, device=device)
        # nbc3 = torch.zeros(self.x_n[2].shape, device=device)

        return [nbc1]#, nbc2, nbc3]

    def make_dbc_labels(self, dbc_fn):
        """Create Dirichlet boundary condition labels."""
        return [dbc_fn(self.x_d[0].detach())]

    def read_fem_solutions(self):
        # Always use large deformation paths
        x_path = "./fem_solutions/membrane/finite/coords_quad_200_subs.txt"
        u_path = "./fem_solutions/membrane/finite/u_200_subs.txt"
        delimiter = " "
        u_fem_np = np.loadtxt(u_path, delimiter=delimiter)[:, :2]
        u_fem_trans = self.u_transform(u_fem_np)
        self.u_fem_full = torch.tensor(u_fem_trans, dtype=torch.float, device=device)
        self.x_fem_np = np.loadtxt(x_path)[:, :2]
        x_fem_np_trans = self.x_transform(self.x_fem_np)
        self.x_fem_full = torch.tensor(x_fem_np_trans, dtype=torch.float, device=device)
        
        # Perform train/val split
        self.create_train_val_split()

    def create_train_val_split(self):
        """Create random train/validation split of FEM data."""
        total_samples = self.u_fem_full.shape[0]
        n_train = int(total_samples * self.split_ratio)
        
        # Create random indices for splitting
        indices = torch.randperm(total_samples)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        # Store original x_fem_np before modifying it
        x_fem_np_full = self.x_fem_np.copy()
        
        # Split the data
        self.u_fem = self.u_fem_full[train_indices]
        self.x_fem = self.x_fem_full[train_indices]
        self.x_fem_np = self.x_fem_full[train_indices.cpu().numpy()]
        
        # Store validation data
        self.u_fem_val = self.u_fem_full[val_indices]
        self.x_fem_val = self.x_fem_full[val_indices]
        self.x_fem_np_val = x_fem_np_full[val_indices.cpu().numpy()]
        
        print(f"FEM data split: {len(train_indices)} training samples, {len(val_indices)} validation samples")

    def x_transform(self, coords, tensor=0):
        mapped_x = (coords[:, 0] - 24) / 24
        mapped_y = 3 * (5 * coords[:, 0] - 8 * coords[:, 1] + 176) / (7 * coords[:, 0] - 528)
        if tensor:
            return torch.stack((mapped_x, mapped_y), dim=1)
        else:
            return np.stack((mapped_x, mapped_y), axis=1)
    
    def u_transform(self, u):
        self.u_max = u.max(axis=0)
        self.u_min = u.min(axis=0)

        u_norm = (u - self.u_min) / (self.u_max - self.u_min)
        self.u_max = torch.tensor(self.u_max, device=device, dtype=torch.float)
        self.u_min = torch.tensor(self.u_min, device=device, dtype=torch.float)
        return u_norm

    def x_push_back(self, coords, tensor=1):
        x_original = 24 * coords[:, 0] + 24
        y_original = -7 * coords[:, 0] * coords[:, 1] + 15 * coords[:, 0] + 15 * coords[:, 1] + 37
        if tensor:
            return torch.stack((x_original, y_original), dim=1)
        else:
            return np.stack((x_original, y_original), axis=1)

    def u_push_back(self, u):
        return u * (self.u_max - self.u_min) + self.u_min
    
    def get_residual(self):
        # This method is not used in large deformation mode
        pass


def neumann_shear(x, magnitude=0.0625):
    label = torch.ones(x.shape).to(device) * magnitude
    label[:, 0] = 0
    return label

