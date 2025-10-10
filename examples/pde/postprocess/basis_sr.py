#!/usr/bin/env python3
"""
Symbolic Regression for MembraneNAM Basis Functions

This script performs symbolic regression on extracted basis functions from trained MembraneNAM models
to discover simplified analytical expressions that capture the learned behavior.

Usage:
    python postprocess/basis_sr.py --exp_name experiment_name --direction x --basis_idx 0
    python postprocess/basis_sr.py --exp_name experiment_name --direction y --basis_idx 1 --max_size 50
"""

import numpy as np
import argparse
import os
from pathlib import Path
import sys

# Add path for imports
sys.path.append("../..")

def load_basis_data(exp_name: str, direction: str = 'x'):
    """Load basis function data from the experiment directory."""
    basis_dir = Path(f"./basis_functions/{exp_name}")
    
    if not basis_dir.exists():
        raise FileNotFoundError(f"Basis functions directory not found: {basis_dir}")
    
    # Load the data files
    data = {}
    try:
        data['encoded'] = np.load(basis_dir / f"encoded_{direction}.npy")
        data['basis'] = np.load(basis_dir / f"basis_{direction}.npy")
        data['grad1'] = np.load(basis_dir / f"grad1_{direction}.npy")
        data['grad2'] = np.load(basis_dir / f"grad2_{direction}.npy")
        print(f"✓ Loaded basis data for {direction}-direction from {basis_dir}")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Required basis function files not found in {basis_dir}: {e}")
    
    return data

def setup_pysr_model(max_size: int = 50, timeout_minutes: int = 30, ncores: int = 4):
    """Set up PySR model with reasonable defaults."""
    try:
        import pysr
        from pysr import PySRRegressor
    except ImportError:
        raise ImportError("PySR not installed. Install with: pip install pysr")
    
    # Initialize Julia dependencies
    try:
        pysr.jl.seval('import Zygote')
    except:
        pysr.jl.seval('''
            import Pkg
            Pkg.add("Zygote")
            import Zygote
        ''')
    
    # Custom loss function for derivative matching
    objective = '''
    function custom_loss(tree, dataset::Dataset{T, L}, options)::L where {T, L}
        pred, grad, flag1 = eval_diff_tree_array(tree, dataset.X, options, 1)
        !flag1 && return L(Inf)
        pred_diff = pred .- dataset.y
        grad_diff = grad .- dataset.weights
        return (sum(pred_diff.^2) + sum(grad_diff.^2)) / length(pred_diff)
    end
    '''
    
    model = PySRRegressor(
        model_selection="accuracy",
        niterations=200,
        binary_operators=["+", "*", "-", "/"],
        unary_operators=["sin", "cos", "exp", "tanh", "square", "cube"],
        nested_constraints={
            "exp": {"exp": 0},
            "sin": {"cos": 0, "sin": 0},
            "cos": {"sin": 0, "cos": 0},
            "tanh": {"tanh": 0}
        },
        maxsize=max_size,
        procs=ncores,
        populations=2 * ncores,
        timeout_in_seconds=timeout_minutes * 60,
        loss_function=objective,
        parsimony=1e-4,
        adaptive_parsimony_scaling=1000
    )
    
    return model

def perform_symbolic_regression(exp_name: str, direction: str, basis_idx: int, 
                               max_size: int = 50, timeout_minutes: int = 30, ncores: int = 4):
    """Perform symbolic regression on a specific basis function."""
    
    # Load basis function data
    data = load_basis_data(exp_name, direction)
    
    # Validate basis index
    n_basis = data['basis'].shape[1]
    if basis_idx >= n_basis:
        raise ValueError(f"Basis index {basis_idx} out of range. Available: 0-{n_basis-1}")
    
    # Prepare data for symbolic regression
    X = data['encoded'][:, basis_idx:basis_idx+1]  # Input features
    y = data['basis'][:, basis_idx]                # Target values

    weights = data['grad1'][:, basis_idx]          # Derivative weights for loss
    
    print(f"Performing symbolic regression on basis function {basis_idx} ({direction}-direction)")
    print(f"Data shape: X={X.shape}, y={y.shape}, weights={weights.shape}")
    
    # Set up model
    model = setup_pysr_model(max_size, timeout_minutes, ncores)
    
    # Create output directory
    output_dir = Path(f"./model_output/{exp_name}/symbolic_regression")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set equation file path
    model.equation_file = str(output_dir / f"{direction}_basis_{basis_idx}.csv")
    
    # Fit the model
    print("Starting symbolic regression...")
    model.fit(X, y, weights=weights)
    
    # Print best equations
    print(f"\nBest equations for {direction}-direction basis function {basis_idx}:")
    print(model.equations_)
    
    return model

def main():
    parser = argparse.ArgumentParser(description="Symbolic regression for MembraneNAM basis functions")
    parser.add_argument("--exp_name", type=str, required=True,
                       help="Name of the experiment")
    parser.add_argument("--direction", type=str, choices=['x', 'y'], default='x',
                       help="Direction to process (x or y)")
    parser.add_argument("--basis_idx", type=int, default=0,
                       help="Index of basis function to process")
    parser.add_argument("--max_size", type=int, default=200,
                       help="Maximum complexity of discovered equations")
    parser.add_argument("--timeout_minutes", type=int, default=120,
                       help="Timeout in minutes")
    parser.add_argument("--ncores", type=int, default=60,
                       help="Number of CPU cores to use")
    
    args = parser.parse_args()
    
    try:
        model = perform_symbolic_regression(
            args.exp_name, 
            args.direction, 
            args.basis_idx,
            args.max_size,
            args.timeout_minutes,
            args.ncores
        )
        print(f"✓ Symbolic regression completed for {args.exp_name}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
