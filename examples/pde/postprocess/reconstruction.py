
import os
import sys
import json
import numpy as np
import torch
import sympy as sym
from pathlib import Path

# Add path for imports
sys.path.append("../..")
from poly_nn.model import MembraneNAM

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_projection(name, direction):
    """
    Given the experiment name, go to model_output/{name}/stage_2, load model.pt
    and retrieve the weights W and biases b of the blk1 of MembraneNAM in the specified direction.
    Then the projection in symbolic form will be 
    W @ [x, y]^T + b
    Return the projection as a symbolic expression.
    """
    # Construct model path
    model_path = f"./model_output/{name}/stage_2/model.pt"
    config_path = f"./model_output/{name}/config.json"
    
    # Check if files exist
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load config to get model parameters
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        arch = config.get("architecture", {})
        layers = arch.get("layers", [64, 64, 1])
        proj_dim = arch.get("proj_dim", 10)
        activation = arch.get("act", "tanh")
    else:
        # Default parameters
        layers = [64, 64, 1]
        proj_dim = 10
        activation = "tanh"
    
    # Create and load model
    model = MembraneNAM(
        in_dim=2,
        enc_dim=proj_dim + 2,
        out_dim=2,
        mlp_layers=layers,
        activation=activation
    )
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    # Extract weights and biases based on direction
    if direction.lower() == 'x':
        blk1 = model.model_x.blk1
    elif direction.lower() == 'y':
        blk1 = model.model_y.blk1
    else:
        raise ValueError(f"Direction must be 'x' or 'y', got '{direction}'")
    
    # Get weights and biases
    if blk1 is not None:
        weight = blk1.weight.cpu().detach().numpy()  # Shape: (proj_dim, 2)
        bias = blk1.bias.cpu().detach().numpy()      # Shape: (proj_dim,)
    else:
        # If blk1 is None, it means the encoding dimension equals input dimension
        # In this case, the projection is just the identity
        weight = np.eye(2)
        bias = np.zeros(2)
    
    # Create symbolic variables
    x, y = sym.symbols('x y')
    coord_vector = sym.Matrix([x, y])
    
    # Create projection expressions
    projections = []
    for i in range(weight.shape[0]):
        # W[i,:] @ [x, y]^T + b[i]
        projection = weight[i, 0] * x + weight[i, 1] * y + bias[i]
        projections.append(projection)
    
    # If no linear encoding (blk1 is None), return original coordinates
    if blk1 is None:
        projections = [x, y]
    
    return projections

def get_basis_functions(name, degree, direction):
    """
    Given the experiment name and polynomial degree, go to model_output/{name}/polyfit_deg{degree}
    and retrieve the polynomial basis functions in the specified direction in symbolic form.
    Also read the coefficient files from basis_functions/{name} and multiply them with the corresponding basis functions.
    """
    # Construct path to polynomial coefficients
    polyfit_path = f"./model_output/{name}/polyfit_deg{degree}"
    coeff_file = f"{polyfit_path}/polynomial_coefficients_basis_func_{direction.lower()}.json"
    
    # Check if file exists
    if not os.path.exists(coeff_file):
        raise FileNotFoundError(f"Coefficient file not found: {coeff_file}")
    
    # Load polynomial coefficients
    with open(coeff_file, 'r') as f:
        coeff_data = json.load(f)
    
    # Load NAM coefficients from basis_functions directory
    basis_functions_path = f"./basis_functions/{name}"
    nam_coeff_file = f"{basis_functions_path}/coefs_{direction.lower()}.npy"
    
    if not os.path.exists(nam_coeff_file):
        raise FileNotFoundError(f"NAM coefficient file not found: {nam_coeff_file}")
    
    # Load NAM coefficients
    nam_coefficients = np.load(nam_coeff_file).flatten()  # Flatten in case it's 2D
    
    # Create symbolic variables
    t = sym.Symbol('t')  # The projection variable
    
    # Extract basis functions
    basis_functions = []
    
    # Sort keys to ensure consistent ordering
    sorted_keys = sorted(coeff_data.keys(), key=lambda k: int(k.split('_')[1]))
    
    if len(sorted_keys) != len(nam_coefficients):
        raise ValueError(f"Mismatch between polynomial basis functions ({len(sorted_keys)}) and NAM coefficients ({len(nam_coefficients)})")
    
    for i, key in enumerate(sorted_keys):
        data = coeff_data[key]
        poly_coefficients = data['coefficients']
        
        # Create polynomial expression
        # Coefficients are ordered from constant term to highest degree
        polynomial = 0
        for j, coeff in enumerate(poly_coefficients):
            polynomial += coeff * (t ** j)
        
        # Multiply by the corresponding NAM coefficient
        nam_coeff = float(nam_coefficients[i])  # Convert to float for sympy
        weighted_polynomial = nam_coeff * polynomial
        
        basis_functions.append(weighted_polynomial)
    
    return basis_functions

def reconstruct_solution(basis_list, projection, degree, return_symbolic=False):
    """
    Assume that the projection and basis_list are obtained in sympy symbolic form from the above two functions.
    len(basis_list) should be equal to len(projection), indicating that they are paired.
    Then back substitute the projection into the corresponding basis function to get the reconstructed solution.
    After the substitution, we get the basis functions all expressed in the same coordinate system (x, y).
    Sum the basis functions to get the final reconstructed solution.
    Rearrange the polynomial terms to be consistent with the ordering of PolyModel in poly_nn/models.py
    Then extract the coefficients and return as a numpy list.
    
    Args:
        basis_list: List of symbolic basis functions
        projection: List of symbolic projection expressions
        degree: Polynomial degree used in basis function fitting (order = degree + 2)
        return_symbolic: If True, also return the symbolic expression
    
    Returns:
        coefficients: numpy array of polynomial coefficients
        symbolic_expr: (optional) symbolic expression if return_symbolic=True
    """
    # Create symbolic variables
    x, y = sym.symbols('x y')
    t = sym.Symbol('t')
    
    # Handle the case where the first two basis functions correspond to identity projection (x, y)
    # and the remaining basis functions correspond to the projection matrix
    reconstructed_solution = 0
    
    # First two basis functions use identity projection (original x, y coordinates)
    if len(basis_list) >= 2:
        # First basis function with x
        substituted_basis_0 = basis_list[0].subs(t, x)
        reconstructed_solution += substituted_basis_0
        
        # Second basis function with y  
        substituted_basis_1 = basis_list[1].subs(t, y)
        reconstructed_solution += substituted_basis_1
    
    # Remaining basis functions use the projection expressions
    num_projected = len(basis_list) - 2  # Number of basis functions that use projections
    num_projections = len(projection)
    
    if num_projected > 0:
        if num_projected != num_projections:
            raise ValueError(f"Length mismatch: projected basis functions ({num_projected}) != projections ({num_projections})")
        
        # Apply projections to the remaining basis functions (starting from index 2)
        for i in range(num_projected):
            basis_func = basis_list[i + 2]  # Start from index 2
            proj_expr = projection[i]       # Start from index 0 of projections
            
            # Substitute the projection expression into the basis function
            substituted_basis = basis_func.subs(t, proj_expr)
            reconstructed_solution += substituted_basis
    
    # Expand the expression to get it in polynomial form
    reconstructed_solution = sym.expand(reconstructed_solution)
    
    # The order of the reconstructed solution should be the degree of the basis functions + 2
    # since the degree in get_basis_function is the polynomial degree used in polyfit to 
    # second order derivative, and the original basis function has two more degrees
    max_order = degree + 2
    
    # Calculate number of terms for the polynomial
    num_terms = (max_order + 1) * (max_order + 2) // 2
    
    # Extract coefficients in the order consistent with PolyModel
    coefficients = np.zeros(num_terms)
    
    # Build the coefficient array following PolyModel ordering
    idx = 0
    for i in range(max_order + 1):
        for j in range(i + 1):
            # Term is x^(i-j) * y^j
            x_power = i - j
            y_power = j
            
            # Extract coefficient for this specific term
            coeff = reconstructed_solution.coeff(x, x_power).coeff(y, y_power)
            
            if coeff is not None:
                try:
                    coefficients[idx] = float(coeff)
                except (TypeError, ValueError):
                    # If the coefficient contains symbolic expressions, try to evaluate
                    try:
                        coefficients[idx] = float(coeff.evalf())
                    except:
                        coefficients[idx] = 0.0
            else:
                coefficients[idx] = 0.0
            
            idx += 1
    if return_symbolic:
        return coefficients, reconstructed_solution
    else:
        return coefficients


def get_polynomial_order_from_coefficients(coefficients):
    """
    Helper function to determine the polynomial order from coefficient array.
    """
    # Number of coefficients = (order + 1) * (order + 2) / 2
    # Solve for order: order^2 + 3*order + 2 - 2*n = 0
    n = len(coefficients)
    order = int((-3 + np.sqrt(9 - 8 + 8*n)) / 2)
    return order


def save_reconstructed_coefficients(coefficients_x, coefficients_y, experiment_name, degree):
    """
    Save reconstructed polynomial coefficients to the polyfit folder.
    
    Args:
        coefficients_x: Numpy array of x-direction polynomial coefficients
        coefficients_y: Numpy array of y-direction polynomial coefficients  
        experiment_name: Name of the experiment (e.g., 'nam_128_10_small_relu3_div_finetune_2')
        degree: Polynomial degree used in reconstruction
    """
    # Create polyfit save path
    polyfit_save_path = f"./model_output/{experiment_name}/polyfit_deg{degree}"
    
    # Ensure directory exists
    os.makedirs(polyfit_save_path, exist_ok=True)
    
    # Save x-direction coefficients
    x_coeff_file = f"{polyfit_save_path}/reconstructed_coefs_x.npy"
    np.save(x_coeff_file, coefficients_x)
    print(f"✓ Saved x-direction coefficients to: {x_coeff_file}")
    
    # Save y-direction coefficients  
    y_coeff_file = f"{polyfit_save_path}/reconstructed_coefs_y.npy"
    np.save(y_coeff_file, coefficients_y)
    print(f"✓ Saved y-direction coefficients to: {y_coeff_file}")
    
    print(f"Coefficients shape: {coefficients_x.shape} (polynomial order {degree + 2})")


def full_reconstruction_pipeline(experiment_name, degree, direction, save_coefficients=True):
    """
    Complete reconstruction pipeline that combines all three functions for a single direction.
    
    Args:
        experiment_name: Name of the experiment
        degree: Polynomial degree for basis functions
        direction: 'x' or 'y' direction
        save_coefficients: Whether to save coefficients to polyfit folder (default: True)
        
    Returns:
        numpy array of polynomial coefficients
    """
    print(f"Running reconstruction pipeline for {direction}-direction: {experiment_name}")
    print(f"Using polynomial degree: {degree}")
    
    # Step 1: Get projection
    projection = get_projection(experiment_name, direction)
    print(f"✓ Got {len(projection)} projection expressions")
    
    # Step 2: Get basis functions
    basis_functions = get_basis_functions(experiment_name, degree, direction)
    print(f"✓ Got {len(basis_functions)} basis functions")
    
    # Step 3: Reconstruct solution
    coefficients = reconstruct_solution(basis_functions, projection, degree=degree)
    print(f"✓ Reconstructed {direction}-direction solution with {len(coefficients)} coefficients")
    
    # Save coefficients if requested
    if save_coefficients:
        # Create the polyfit save path
        polyfit_save_path = f"./model_output/{experiment_name}/polyfit_deg{degree}"
        os.makedirs(polyfit_save_path, exist_ok=True)
        
        # Save direction-specific coefficients
        coeff_file = f"{polyfit_save_path}/reconstructed_coefs_{direction}.npy"
        np.save(coeff_file, coefficients)
        print(f"✓ Saved {direction}-direction coefficients to: {coeff_file}")
    
    return coefficients


def print_symbolic_expression(expr, name):
    """
    Print a symbolic expression in a readable format.
    
    Args:
        expr: Sympy expression
        name: Name of the expression (e.g., 'x-direction', 'y-direction')
    """
    print(f"\nFull symbolic expression for {name}:")
    print("=" * 60)
    
    # Convert to polynomial and get terms
    x, y = sym.symbols('x y')
    expanded = sym.expand(expr)
    
    # Try to collect terms by degree
    try:
        # Get all terms
        if hasattr(expanded, 'as_ordered_terms'):
            terms = expanded.as_ordered_terms()
        else:
            terms = [expanded]
        
        print(f"Total terms: {len(terms)}")
        print("Full expression:")
        print()
        
        for i, term in enumerate(terms):
            if i > 0:
                if str(term).startswith('-'):
                    print(f" {term}")
                else:
                    print(f" + {term}")
            else:
                print(f"{term}")
            
    except Exception as e:
        print(f"Expression (simplified): {expanded}")
        print(f"Note: Could not parse terms individually: {e}")
    
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="MembraneNAM reconstruction pipeline - convert neural networks back to polynomial form")
    parser.add_argument("--exp_name", type=str, default="your_exp_name",
                       help="Name of the experiment (default: your_exp_name)")
    parser.add_argument("--degree", type=int, default=9,
                       help="Polynomial degree for basis functions (default: 9)")
    
    args = parser.parse_args()
    
    # Test the reconstruction pipeline
    degree = args.degree
    experiment_name = args.exp_name
    
    print(f"Testing reconstruction for experiment: {experiment_name}")
    print(f"Using polynomial degree: {degree}")
    print("-" * 60)
    
    try:
        # Test the full pipeline for each direction
        print("Testing full reconstruction pipeline...")
        coefficients_x = None
        coefficients_y = None
        
        for direction in ['x', 'y']:
            coefficients = full_reconstruction_pipeline(experiment_name, degree, direction, save_coefficients=True)
            print(f"✓ Pipeline {direction}-direction: {len(coefficients)} coefficients")
            
            # Store coefficients for evaluation
            if direction == 'x':
                coefficients_x = coefficients
            else:
                coefficients_y = coefficients
        
        # Evaluate both solutions at x=1, y=0 using the coefficients
        print("\nEvaluating reconstructed solutions at (x=1, y=0):")
        print("=" * 60)
        
        # For polynomial evaluation, we need to manually compute the sum
        # Following the PolyModel ordering: sum over i,j where term = x^(i-j) * y^j
        x_val, y_val = 1.0, 0.0
        
        # Calculate maximum order
        max_order = degree + 2
        
        # Evaluate x-direction polynomial
        ux_at_point = 0.0
        idx = 0
        for i in range(max_order + 1):
            for j in range(i + 1):
                x_power = i - j
                y_power = j
                term_value = (x_val ** x_power) * (y_val ** y_power)
                ux_at_point += coefficients_x[idx] * term_value
                idx += 1
        
        # Evaluate y-direction polynomial
        uy_at_point = 0.0
        idx = 0
        for i in range(max_order + 1):
            for j in range(i + 1):
                x_power = i - j
                y_power = j
                term_value = (x_val ** x_power) * (y_val ** y_power)
                uy_at_point += coefficients_y[idx] * term_value
                idx += 1
        
        print(f"u_x(1, 0) = {ux_at_point}")
        print(f"u_y(1, 0) = {uy_at_point}")
        print(f"Displacement vector at (1, 0): [{ux_at_point}, {uy_at_point}]")
        displacement_magnitude = np.sqrt(ux_at_point**2 + uy_at_point**2)
        print(f"Displacement magnitude at (1, 0): {displacement_magnitude}")
        print("=" * 60)

        print("\n" + "=" * 60)
        print("RECONSTRUCTION TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Error during reconstruction: {e}")
        import traceback
        traceback.print_exc()