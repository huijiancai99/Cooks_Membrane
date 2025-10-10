#!/usr/bin/env python3
"""
MembraneNAM Basis Function and Derivative Extraction Tool

This script extracts and analyzes basis functions and their derivatives from trained MembraneNAM models.
It provides functionality to:
1. Load trained MembraneNAM models
2. Extract individual basis functions for both x and y displacement components
3. Compute first and second order derivatives of basis functions
4. Analyze coefficient importance
5. Visualize basis functions and derivatives over the domain
6. Save basis function data, derivatives, and visualizations

Usage:
    python postprocess/basis.py --exp_name experiment_name
    python postprocess/basis.py --exp_name experiment_name --resolution 50
    python postprocess/basis.py --exp_name experiment_name --domain -1.0 1.0 -1.0 1.0
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import sys
import argparse
import json
from typing import Tuple, List, Dict, Optional
from pathlib import Path

# Add path for imports
sys.path.append("../..")
from poly_nn.model import MembraneNAM

# Set up device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class MembraneNAMPostProcessor:
    """
    Postprocessor for extracting and analyzing basis functions from MembraneNAM models.
    """
    
    def __init__(self, exp_name: str):
        """
        Initialize the postprocessor.
        
        Args:
            exp_name: Name of the experiment
        """
        self.exp_name = exp_name
        self.model_path = Path(f"./model_output/{exp_name}/stage_2")
        self.config_path = Path(f"./model_output/{exp_name}/config.json")
        self.config = self._load_config()
        self.model = self._load_model()
        
        # Use the provided experiment name directly
        self.experiment_name = exp_name
        
        print(f"Using experiment name: {self.experiment_name}")
        print(f"Model path: {self.model_path}")
        print(f"Config path: {self.config_path}")
        
    def _load_config(self) -> Dict:
        """Load model configuration."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                return json.load(f)
        else:
            print(f"Config file not found at {self.config_path}, using default configuration")
        
        # Default configuration for MembraneNAM
        return {
            "architecture": {
                "layers": [64, 64, 1],
                "proj_dim": 10,
                "act": "tanh"
            }
        }
    
    def _load_model(self) -> MembraneNAM:
        """Load the trained MembraneNAM model."""
        # Extract model parameters from config
        arch = self.config.get("architecture", {})
        layers = arch.get("layers", [64, 64, 1])
        proj_dim = arch.get("proj_dim", 10)
        activation = arch.get("act", "tanh")
        
        # Create model
        model = MembraneNAM(
            in_dim=2,
            enc_dim=proj_dim + 2,
            out_dim=2,
            mlp_layers=layers,
            activation=activation
        )
        
        # Load state dict
        model_file = self.model_path / "model.pt"
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        state_dict = torch.load(model_file, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        return model
    
    def extract_coefficients(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract polynomial coefficients from the model.
        
        Returns:
            Tuple of (x_coefficients, y_coefficients)
        """
        with torch.no_grad():
            coefs_x = self.model.model_x.blk2[0].getTermWeights()[0].cpu().detach().numpy()
            coefs_y = self.model.model_y.blk2[0].getTermWeights()[0].cpu().detach().numpy()
        
        return coefs_x, coefs_y
    
    def get_encoded_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get encoded features for both x and y models.
        
        Args:
            x: Input coordinates [N, 2]
            
        Returns:
            Tuple of (encoded_x, encoded_y) features
        """
        with torch.no_grad():
            encoded_x = self.model.model_x.encode(x)
            encoded_y = self.model.model_y.encode(x)
        
        return encoded_x, encoded_y
    
    def extract_basis_functions(self, 
                              domain_bounds: Tuple[float, float, float, float] = (-1.0, 1.0, -1.0, 1.0),
                              resolution: int = 100) -> Dict:
        """
        Extract basis functions and their derivatives over a specified domain.
        
        Args:
            domain_bounds: (x_min, x_max, y_min, y_max) domain boundaries
            resolution: Grid resolution for evaluation
            
        Returns:
            Dictionary containing basis function data and derivatives
        """
        x_min, x_max, y_min, y_max = domain_bounds
        
        # Create evaluation grid
        x_coords = torch.linspace(x_min, x_max, resolution, device=device)
        y_coords = torch.linspace(y_min, y_max, resolution, device=device)
        xx, yy = torch.meshgrid(x_coords, y_coords, indexing='ij')
        grid_points = torch.stack([xx.flatten(), yy.flatten()], dim=1).requires_grad_(True)
        
        total_points = grid_points.shape[0]
        print(f"Processing {total_points} points")
        
        # Forward pass
        encoded_x = self.model.model_x.encode(grid_points)
        encoded_y = self.model.model_y.encode(grid_points)
        encoded_x.requires_grad_(True)
        encoded_y.requires_grad_(True)
        
        basis_x = self.model.model_x.blk2[0].get_shape_functions_1st_order(encoded_x)
        basis_y = self.model.model_y.blk2[0].get_shape_functions_1st_order(encoded_y)
        num_basis_x = basis_x.shape[1]
        num_basis_y = basis_y.shape[1] 
        num_encoded_x = encoded_x.shape[1]
        num_encoded_y = encoded_y.shape[1]
        
        print(f"Basis functions: X={num_basis_x}, Y={num_basis_y}")
        print(f"Encoded dimensions: X={num_encoded_x}, Y={num_encoded_y}")
        
        # Store basis functions and encoded features
        basis_x_all = basis_x.detach().cpu().numpy()
        basis_y_all = basis_y.detach().cpu().numpy()
        encoded_x_all = encoded_x.detach().cpu().numpy()
        encoded_y_all = encoded_y.detach().cpu().numpy()
        
        # Compute derivatives only for diagonal terms (basis_i w.r.t. encoded_i)
        max_derivatives_x = min(num_basis_x, num_encoded_x)
        max_derivatives_y = min(num_basis_y, num_encoded_y)
        
        # Initialize derivative arrays
        grad1_x_all = np.zeros((total_points, max_derivatives_x))
        grad1_y_all = np.zeros((total_points, max_derivatives_y))
        grad2_x_all = np.zeros((total_points, max_derivatives_x))
        grad2_y_all = np.zeros((total_points, max_derivatives_y))
        
        # X derivatives (diagonal terms only: basis_i w.r.t. encoded_i)
        for i in range(max_derivatives_x):
            # First derivative: d(basis_i)/d(encoded_i)
            grad1_i = torch.autograd.grad(basis_x[:, i].sum(), encoded_x, 
                                        create_graph=True, retain_graph=True)[0]
            grad1_x_all[:, i] = grad1_i[:, i].detach().cpu().numpy()
            
            # Second derivative: d²(basis_i)/d(encoded_i)²
            grad2_i = torch.autograd.grad(grad1_i[:, i].sum(), encoded_x, 
                                        retain_graph=True)[0]
            grad2_x_all[:, i] = grad2_i[:, i].detach().cpu().numpy()
        
        # Y derivatives (diagonal terms only: basis_i w.r.t. encoded_i)
        for i in range(max_derivatives_y):
            # First derivative: d(basis_i)/d(encoded_i)
            grad1_i = torch.autograd.grad(basis_y[:, i].sum(), encoded_y, 
                                        create_graph=True, retain_graph=True)[0]
            grad1_y_all[:, i] = grad1_i[:, i].detach().cpu().numpy()
            
            # Second derivative: d²(basis_i)/d(encoded_i)²
            grad2_i = torch.autograd.grad(grad1_i[:, i].sum(), encoded_y, 
                                        retain_graph=True)[0]
            grad2_y_all[:, i] = grad2_i[:, i].detach().cpu().numpy()
        
        # Store all data in efficient vector format (spatial_points, num_basis)
        # This is more flexible and commonly used
        
        return {
            'x_coords': x_coords.cpu().numpy(),
            'y_coords': y_coords.cpu().numpy(),
            'xx': xx.detach().cpu().numpy(),
            'yy': yy.detach().cpu().numpy(),
            'grid_points': grid_points.detach().cpu().numpy(),  # Add flattened grid points
            'basis_x': basis_x_all,  # Keep in vector format: (total_points, num_basis)
            'basis_y': basis_y_all,  # Keep in vector format: (total_points, num_basis)
            # Store derivatives in efficient 2D format (spatial_points, num_basis)
            'grad1_x': grad1_x_all,  # Shape: (total_points, num_basis) - diagonal terms only
            'grad1_y': grad1_y_all,  # Shape: (total_points, num_basis) - diagonal terms only  
            'grad2_x': grad2_x_all,  # Shape: (total_points, num_basis) - diagonal terms only
            'grad2_y': grad2_y_all,  # Shape: (total_points, num_basis) - diagonal terms only
            'encoded_x': encoded_x_all,
            'encoded_y': encoded_y_all,
            'num_basis_x': num_basis_x,
            'num_basis_y': num_basis_y,
            'resolution': resolution,  # Add resolution info for reshaping when needed
            'derivative_info': {
                'diagonal_only': True,
                'max_derivatives_x': max_derivatives_x,
                'max_derivatives_y': max_derivatives_y,
                'format': '2D_efficient'  # Indicate efficient storage format
            }
        }
    
    def visualize_basis_functions(self, 
                                basis_data: Dict,
                                save_path: Optional[str] = None,
                                max_functions: int = 12,
                                figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Visualize the extracted basis functions as function values vs encoded features.
        
        Args:
            basis_data: Output from extract_basis_functions()
            save_path: Optional path to save visualizations
            max_functions: Maximum number of basis functions to plot
            figsize: Figure size for plots
        """
        # Plot X displacement basis functions vs encoded features
        num_x = min(basis_data['num_basis_x'], max_functions)
        cols = 4
        rows = (num_x + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('X-Displacement Basis Functions vs Encoded Features', fontsize=16)
        
        encoded_x = basis_data['encoded_x']
        basis_x = basis_data['basis_x'].reshape(-1, basis_data['num_basis_x'])
        
        for i in range(num_x):
            row, col = divmod(i, cols)
            ax = axes[row, col]
            
            # Plot basis function value vs the i-th encoded feature
            if i < encoded_x.shape[1]:
                encoded_feature = encoded_x[:, i]
                basis_values = basis_x[:, i]
                
                # Sort by encoded feature for cleaner plotting
                sort_idx = np.argsort(encoded_feature)
                ax.plot(encoded_feature[sort_idx], basis_values[sort_idx], 'b-', linewidth=1.5)
                ax.scatter(encoded_feature[::10], basis_values[::10], c='red', s=10, alpha=0.6)
                
                ax.set_title(f'Basis X_{i+1} vs Encoded Feature {i+1}')
                ax.set_xlabel(f'Encoded Feature {i+1}')
                ax.set_ylabel(f'Basis Function X_{i+1}')
                ax.grid(True, alpha=0.3)
            else:
                ax.set_visible(False)
        
        # Hide unused subplots
        for i in range(num_x, rows * cols):
            row, col = divmod(i, cols)
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_basis_x.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Plot Y displacement basis functions vs encoded features
        num_y = min(basis_data['num_basis_y'], max_functions)
        rows = (num_y + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle('Y-Displacement Basis Functions vs Encoded Features', fontsize=16)
        
        encoded_y = basis_data['encoded_y']
        basis_y = basis_data['basis_y'].reshape(-1, basis_data['num_basis_y'])
        
        for i in range(num_y):
            row, col = divmod(i, cols)
            ax = axes[row, col]
            
            # Plot basis function value vs the i-th encoded feature
            if i < encoded_y.shape[1]:
                encoded_feature = encoded_y[:, i]
                basis_values = basis_y[:, i]
                
                # Sort by encoded feature for cleaner plotting
                sort_idx = np.argsort(encoded_feature)
                ax.plot(encoded_feature[sort_idx], basis_values[sort_idx], 'b-', linewidth=1.5)
                ax.scatter(encoded_feature[::10], basis_values[::10], c='red', s=10, alpha=0.6)
                
                ax.set_title(f'Basis Y_{i+1} vs Encoded Feature {i+1}')
                ax.set_xlabel(f'Encoded Feature {i+1}')
                ax.set_ylabel(f'Basis Function Y_{i+1}')
                ax.grid(True, alpha=0.3)
            else:
                ax.set_visible(False)
        
        # Hide unused subplots
        for i in range(num_y, rows * cols):
            row, col = divmod(i, cols)
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_basis_y.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_coefficient_importance(self) -> Dict:
        """
        Analyze the importance of different basis functions based on coefficient magnitudes.
        
        Returns:
            Dictionary with coefficient analysis
        """
        coefs_x, coefs_y = self.extract_coefficients()
        
        # Calculate importance metrics
        abs_coefs_x = np.abs(coefs_x).flatten()
        abs_coefs_y = np.abs(coefs_y).flatten()
        
        # Sort by importance
        x_importance_order = np.argsort(abs_coefs_x)[::-1]
        y_importance_order = np.argsort(abs_coefs_y)[::-1]
        
        return {
            'coefs_x': coefs_x,
            'coefs_y': coefs_y,
            'abs_coefs_x': abs_coefs_x,
            'abs_coefs_y': abs_coefs_y,
            'x_importance_order': x_importance_order,
            'y_importance_order': y_importance_order,
            'x_total_magnitude': np.sum(abs_coefs_x),
            'y_total_magnitude': np.sum(abs_coefs_y)
        }
    
    def plot_coefficient_importance(self, 
                                  coef_analysis: Dict,
                                  save_path: Optional[str] = None,
                                  top_k: int = 20) -> None:
        """
        Plot coefficient importance analysis.
        
        Args:
            coef_analysis: Output from analyze_coefficient_importance()
            save_path: Optional path to save plot
            top_k: Number of top coefficients to show
        """
        # Limit top_k to the actual number of coefficients available
        actual_top_k_x = min(top_k, len(coef_analysis['abs_coefs_x']))
        actual_top_k_y = min(top_k, len(coef_analysis['abs_coefs_y']))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # X coefficients
        x_order = coef_analysis['x_importance_order'][:actual_top_k_x]
        x_values = coef_analysis['abs_coefs_x'][x_order]
        ax1.bar(range(actual_top_k_x), x_values)
        ax1.set_title('Top X-Displacement Coefficient Magnitudes')
        ax1.set_xlabel('Basis Function Index (by importance)')
        ax1.set_ylabel('|Coefficient|')
        ax1.set_xticks(range(0, actual_top_k_x, max(1, actual_top_k_x//10)))
        ax1.set_xticklabels([str(x_order[i]) for i in range(0, actual_top_k_x, max(1, actual_top_k_x//10))])
        
        # Y coefficients
        y_order = coef_analysis['y_importance_order'][:actual_top_k_y]
        y_values = coef_analysis['abs_coefs_y'][y_order]
        ax2.bar(range(actual_top_k_y), y_values)
        ax2.set_title('Top Y-Displacement Coefficient Magnitudes')
        ax2.set_xlabel('Basis Function Index (by importance)')
        ax2.set_ylabel('|Coefficient|')
        ax2.set_xticks(range(0, actual_top_k_y, max(1, actual_top_k_y//10)))
        ax2.set_xticklabels([str(y_order[i]) for i in range(0, actual_top_k_y, max(1, actual_top_k_y//10))])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}_coefficient_importance.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_basis_data(self, 
                       basis_data: Dict, 
                       coef_analysis: Dict) -> str:
        """
        Save extracted basis function data to files.
        
        Args:
            basis_data: Output from extract_basis_functions()
            coef_analysis: Output from analyze_coefficient_importance()
            
        Returns:
            Path where data was saved
        """
        save_dir = f"./basis_functions/{self.experiment_name}"
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save basis functions in vector format (more commonly used)
        np.save(save_path / "basis_x.npy", basis_data['basis_x'])  # Shape: (total_points, num_basis)
        np.save(save_path / "basis_y.npy", basis_data['basis_y'])  # Shape: (total_points, num_basis)
        np.save(save_path / "grid_points.npy", basis_data['grid_points'])  # Flattened grid points

        # Save coefficients
        np.save(save_path / "coefs_x.npy", coef_analysis['coefs_x'])
        np.save(save_path / "coefs_y.npy", coef_analysis['coefs_y'])
        
        # Save encoded features
        np.save(save_path / "encoded_x.npy", basis_data['encoded_x'])
        np.save(save_path / "encoded_y.npy", basis_data['encoded_y'])
        
        # Save derivatives (always included now)
        np.save(save_path / "grad1_x.npy", basis_data['grad1_x'])
        np.save(save_path / "grad1_y.npy", basis_data['grad1_y'])
        np.save(save_path / "grad2_x.npy", basis_data['grad2_x'])
        np.save(save_path / "grad2_y.npy", basis_data['grad2_y'])
        print("Saved basis function derivatives")
        
        # Save metadata
        metadata = {
            'num_basis_x': basis_data['num_basis_x'],
            'num_basis_y': basis_data['num_basis_y'],
            'resolution': basis_data['resolution'],
            'model_path': str(self.model_path),
            'config': self.config,
            'has_derivatives': True,
            'derivative_info': basis_data.get('derivative_info', {})
        }
        
        with open(save_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Basis function data saved to: {save_path}")
        return str(save_path)

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Extract basis functions and derivatives from MembraneNAM models")
    parser.add_argument("--exp_name", type=str, required=True,
                       help="Name of the experiment (looks for model at ./model_output/{exp_name}/stage_2/model.pt)")
    parser.add_argument("--domain", type=float, nargs=4, default=[-1.0, 1.0, -1.0, 1.0],
                       help="Domain bounds: x_min x_max y_min y_max")
    parser.add_argument("--resolution", type=int, default=100,
                       help="Grid resolution for basis function evaluation")
    parser.add_argument("--max_functions", type=int, default=12,
                       help="Maximum number of basis functions to visualize")
    
    args = parser.parse_args()
    
    print(f"Processing experiment: {args.exp_name}")
    
    # Initialize postprocessor
    postprocessor = MembraneNAMPostProcessor(args.exp_name)
    
    # Extract basis functions with derivatives
    print("Extracting basis functions with derivatives...")
    basis_data = postprocessor.extract_basis_functions(
        domain_bounds=tuple(args.domain),
        resolution=args.resolution
    )
    
    print(f"Found {basis_data['num_basis_x']} X-displacement basis functions")
    print(f"Found {basis_data['num_basis_y']} Y-displacement basis functions")
    print("Extracted first and second derivatives")
    
    # Analyze coefficients
    print("Analyzing coefficient importance...")
    coef_analysis = postprocessor.analyze_coefficient_importance()
    
    # Output directory is fixed based on experiment name
    output_path = Path(f"./basis_functions/{postprocessor.experiment_name}")
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_path}")
    
    # Generate visualizations
    print("Generating visualizations...")
    save_prefix = str(output_path / "basis_functions")
    
    postprocessor.visualize_basis_functions(
        basis_data, 
        save_path=save_prefix,
        max_functions=args.max_functions
    )
    
    postprocessor.plot_coefficient_importance(
        coef_analysis,
        save_path=save_prefix
    )
    
    # Save data with derivatives
    print("Saving analysis data...")
    saved_path = postprocessor.save_basis_data(basis_data, coef_analysis)
    
    print(f"Basis function extraction complete!")
    print(f"Results saved to: {saved_path}")
    print("Files saved:")
    print("  - basis_x.npy, basis_y.npy: Basis function values (vector format)")
    print("  - grid_points.npy: Evaluation points")
    print("  - grad1_x.npy, grad1_y.npy: First derivatives")
    print("  - grad2_x.npy, grad2_y.npy: Second derivatives")
    print("  - encoded_x.npy, encoded_y.npy: Encoded features")
    print("  - coefs_x.npy, coefs_y.npy: Linear coefficients")
    print("  - metadata.json: Analysis metadata")

if __name__ == "__main__":
    main()
