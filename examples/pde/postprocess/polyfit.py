"""
Polynomial fitting for MembraneNAM basis function second derivatives.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


class BasisFunctionPolynomialFitter:
    """Fit polynomials to derivatives of basis functions from MembraneNAM models."""
    
    def __init__(self, experiment_path: str, direction: str = 'x'):
        self.experiment_path = Path(experiment_path)
        self.experiment_name = self.experiment_path.name
        self.direction = direction
        self._load_data()
    
    def _load_data(self):
        """Load all basis function derivative data for the specified direction."""
        # Load metadata
        with open(self.experiment_path / "metadata.json", 'r') as f:
            self.metadata = json.load(f)
        
        # Load arrays - using derivatives and basis functions for the specified direction
        self.grad2 = np.load(self.experiment_path / f"grad2_{self.direction}.npy")
        self.grad1 = np.load(self.experiment_path / f"grad1_{self.direction}.npy")
        self.basis = np.load(self.experiment_path / f"basis_{self.direction}.npy")  # Now in vector format
        self.coefs = np.load(self.experiment_path / f"coefs_{self.direction}.npy")
        self.encoded = np.load(self.experiment_path / f"encoded_{self.direction}.npy")
        self.grid_points = np.load(self.experiment_path / "grid_points.npy")  # Flattened grid points
        
        # Get derivative info
        derivative_info = self.metadata['derivative_info']
        
        # Expect new efficient 2D format: (spatial_points, num_basis)
        self.max_derivatives = derivative_info[f'max_derivatives_{self.direction}']
        self.resolution = self.metadata['resolution']
        
        print(f"Loaded basis functions and derivatives from {self.experiment_path} ({self.direction}-direction)")
        print(f"Available data: Basis functions (vector format), 1st derivatives, 2nd derivatives")
        print(f"Derivatives available: {self.max_derivatives}")
        print(f"Original basis functions: {self.metadata[f'num_basis_{self.direction}']}")
        print(f"Data shapes: basis={self.basis.shape}, grad1={self.grad1.shape}, grad2={self.grad2.shape}")
    
    def fit_polynomial_to_basis(self, basis_idx=0, degree=2):
        """Fit polynomial to a basis function second derivative."""
        # Get data - using second derivatives in vector format
        # No need to reshape since data is already in vector format
        derivative_data = self.grad2[:, basis_idx]
        encoded_features = self.encoded[:, basis_idx] if basis_idx < self.encoded.shape[1] else self.encoded[:, 0]
        
        # Prepare data - already in vector format
        derivative_values = derivative_data  # No need to flatten
        encoded_features_reshaped = encoded_features.reshape(-1, 1)
        
        # Fit polynomial
        poly = PolynomialFeatures(degree=degree, include_bias=True)
        X_poly = poly.fit_transform(encoded_features_reshaped)
        reg = LinearRegression()
        reg.fit(X_poly, derivative_values)
        derivative_pred = reg.predict(X_poly)
        
        # Calculate metrics
        r2 = r2_score(derivative_values, derivative_pred)
        mse = mean_squared_error(derivative_values, derivative_pred)
        
        # Return results without storing in class
        results = {
            'basis_idx': basis_idx,
            'degree': degree,
            'coefficients': reg.coef_,
            'intercept': reg.intercept_,
            'r2_score': r2,
            'rmse': np.sqrt(mse),
            'original_values': derivative_data,
            'predicted_values': derivative_pred.reshape(derivative_data.shape),
            'encoded_features': encoded_features,
            'derivative_values_flat': derivative_values,
            'predicted_values_flat': derivative_pred
        }
        
        return results
    
    def integrate_polynomial_coefficients(self, coeffs, degree):
        """
        Integrate polynomial coefficients to get the antiderivative.
        
        Args:
            coeffs: Polynomial coefficients from sklearn PolynomialFeatures order
            degree: Original polynomial degree
            
        Returns:
            Integrated coefficients (with constant term to be determined)
        """
        # For 1D polynomial: f(x) = a_n*x^n + ... + a_1*x + a_0
        # Integral: F(x) = a_n/(n+1)*x^(n+1) + ... + a_1/2*x^2 + a_0*x + C
        
        integrated_coeffs = np.zeros(len(coeffs) + 1)  # Add space for constant
        
        # The first coefficient (index 0) is the constant term in original polynomial
        # When integrated, it becomes the linear term
        integrated_coeffs[1] = coeffs[0]  # constant -> linear term
        
        # For higher order terms: coefficient for x^n becomes coefficient/(n+1) for x^(n+1)
        for i in range(1, len(coeffs)):
            power = i
            integrated_coeffs[i + 1] = coeffs[i] / (power + 1)
        
        # integrated_coeffs[0] will be the constant of integration (to be fitted)
        
        return integrated_coeffs
    
    def fit_from_derivative(self, higher_order_fit, target_data, encoded_features, 
                           basis_idx=0):
        """
        Generic function to fit a function by integrating its derivative polynomial and fitting the constant term.
        
        Args:
            higher_order_fit: Dictionary containing polynomial fit of the derivative
            target_data: The actual data we want to fit (2D array)
            encoded_features: Encoded features for this basis function
            basis_idx: Index of basis function
            
        Returns:
            Dictionary with fit results
        """
        # Get the higher-order polynomial coefficients
        sklearn_coeffs = higher_order_fit['coefficients']
        sklearn_intercept = higher_order_fit['intercept']
        higher_degree = higher_order_fit['degree']
        
        # Construct actual polynomial coefficients: [constant, linear, quadratic, ...]
        # sklearn stores: intercept separately, coefficients = [0, linear, quadratic, ...]
        actual_coeffs = np.zeros(len(sklearn_coeffs))
        actual_coeffs[0] = sklearn_intercept  # constant term
        actual_coeffs[1:] = sklearn_coeffs[1:]  # skip the first 0 coefficient
        
        # Integrate the actual polynomial coefficients
        integrated_coeffs = self.integrate_polynomial_coefficients(actual_coeffs, higher_degree)
        
        # Create polynomial features for the integrated polynomial
        poly = PolynomialFeatures(degree=higher_degree+1, include_bias=True)
        encoded_features_reshaped = encoded_features.reshape(-1, 1)
        X_poly = poly.fit_transform(encoded_features_reshaped)
        
        # Fit only the constant term (integration constant)
        poly_pred = X_poly[:, 1:] @ integrated_coeffs[1:]  # Exclude constant term
        target_flat = target_data.flatten()
        
        # Fit constant term
        constant_term = np.mean(target_flat - poly_pred)
        full_pred = poly_pred + constant_term
        
        # Complete coefficients
        complete_coeffs = integrated_coeffs.copy()
        complete_coeffs[0] = constant_term
        fitted_terms = {'constant': constant_term}
        
        # Calculate metrics
        target_flat = target_data.flatten()
        r2 = r2_score(target_flat, full_pred)
        mse = mean_squared_error(target_flat, full_pred)
        
        # Store results in sklearn-compatible format
        # Convert complete_coeffs back to sklearn format: [0, coef1, coef2, ...] + separate intercept
        sklearn_coeffs = np.zeros_like(complete_coeffs)
        sklearn_coeffs[0] = 0.0  # Always 0 for sklearn
        sklearn_coeffs[1:] = complete_coeffs[1:]  # Higher order terms
        sklearn_intercept = complete_coeffs[0]  # Constant term goes to intercept
        
        results = {
            'basis_idx': basis_idx,
            'degree': higher_degree + 1,
            'coefficients': sklearn_coeffs,  # In sklearn format
            'intercept': sklearn_intercept,   # Separate intercept
            'fitted_terms': fitted_terms,
            'r2_score': r2,
            'mse': mse,
            'rmse': np.sqrt(mse),
            'original_values': target_data,
            'predicted_values': full_pred.reshape(target_data.shape),
            'encoded_features': encoded_features,
            'higher_order_fit': higher_order_fit,
            'method': 'integration_fit'
        }
        
        return results

    def plot_all_basis_functions(self, fit_results, degree=2, data_type='second_derivative'):
        """Plot all basis function derivatives/values and their polynomial fits using pre-computed results."""
        # Create appropriate titles and labels based on data type
        data_type_info = {
            'second_derivative': {
                'title_suffix': 'Second Derivatives',
                'ylabel': 'Second Derivative',
                'label_prefix': '2nd Deriv.'
            },
            'first_derivative': {
                'title_suffix': 'First Derivatives', 
                'ylabel': 'First Derivative',
                'label_prefix': '1st Deriv.'
            },
            'basis_function': {
                'title_suffix': 'Basis Functions',
                'ylabel': 'Basis Function Value', 
                'label_prefix': 'Basis Func.'
            }
        }
        
        info = data_type_info[data_type]
        
        # Plot
        num_results = len(fit_results)
        cols = 4
        rows = int(np.ceil(num_results / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4*rows))
        fig.suptitle(f'{info["title_suffix"]} vs Polynomial Fits (degree {degree})', fontsize=16)
        
        if rows == 1:
            axes = axes.reshape(1, -1)
        axes_flat = axes.flatten()
        
        r2_scores = []
        for i, fit_result in enumerate(fit_results):
            r2_scores.append(fit_result['r2_score'])
            
            encoded_features = fit_result['encoded_features']
            
            # Use fit_from_derivative data format
            original_values = fit_result['original_values'].flatten()
            predicted_values = fit_result['predicted_values'].flatten()
            
            # Sort for smooth plotting
            sort_idx = np.argsort(encoded_features)
            encoded_sorted = encoded_features[sort_idx]
            original_sorted = original_values[sort_idx]
            predicted_sorted = predicted_values[sort_idx]
            
            axes_flat[i].plot(encoded_sorted, original_sorted, 'b-', alpha=0.8, 
                               linewidth=2, label='Original')
            axes_flat[i].plot(encoded_sorted, predicted_sorted, 'r--', alpha=0.9, 
                               linewidth=2, label='Polynomial Fit')
            
            axes_flat[i].set_title(f'{info["label_prefix"]} {i} (R²={fit_result["r2_score"]:.3f})')
            axes_flat[i].set_xlabel('Encoded Feature')
            axes_flat[i].set_ylabel(info['ylabel'])
            axes_flat[i].legend()
            axes_flat[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(num_results, len(axes_flat)):
            axes_flat[i].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot with appropriate filename
        save_dir = f"./model_output/{self.experiment_name}/polyfit_deg{degree}"
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        data_type_map = {
            'second_derivative': 'second_derivatives',
            'first_derivative': 'first_derivatives',
            'basis_function': 'basis_functions'
        }
        plot_suffix = data_type_map[data_type]
        
        save_path = f"{save_dir}/{plot_suffix}_{self.direction}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"{info['title_suffix'].lower()} plot saved to {save_path}")
        plt.close()  # Close the figure instead of showing it to avoid interference
        
        # Print summary using collected R² scores
        print(f"\n{info['title_suffix']} Fitting Summary (degree {degree}):")
        print(f"Mean R²={np.mean(r2_scores):.4f}, Std={np.std(r2_scores):.4f}")
    
    def save_polynomial_coefficients(self, fit_results, save_dir=None, degree=2, data_type='second_derivative'):
        """Save polynomial coefficients for any derivative order given pre-computed fit results."""
        if save_dir is None:
            save_dir = f"./model_output/{self.experiment_name}/polyfit_deg{degree}"
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save coefficients from provided results
        coeffs = {}
        for i, result in enumerate(fit_results):
            key = f"basis_{i}_deg{degree}"
            # Combine intercept with coefficients (intercept becomes first coefficient)
            full_coefficients = [float(result['intercept'])] + result['coefficients'][1:].tolist()
            
            # Handle optional fields that might not be present in all result types
            coeffs[key] = {
                'coefficients': full_coefficients,
                'r2_score': float(result['r2_score']),
                'rmse': float(result['rmse']),
                'basis_idx': result['basis_idx'],
                'degree': result['degree'],
                'data_type': data_type
            }
        
        # Create appropriate filenames based on data type
        data_type_map = {
            'second_derivative': '2nd_deriv',
            'first_derivative': '1st_deriv', 
            'basis_function': 'basis_func'
        }
        suffix = data_type_map[data_type]
        
        filename = f'polynomial_coefficients_{suffix}_{self.direction}.json'
        
        with open(save_path / filename, 'w') as f:
            json.dump(coeffs, f, indent=2)
        
        print(f"{data_type.replace('_', ' ').title()} polynomial coefficients saved to {save_path}")


def main(degree=11, experiment='hydra_small_test', direction='x'):
    """Complete polynomial fitting chain: 2nd derivatives → 1st derivatives → basis functions."""
    print(f"=== Complete Polynomial Fitting Chain Demo (degree {degree}, {direction}-direction) ===\n")
    
    exp_path = f"../basis_functions/{experiment}"
    if not Path(exp_path).exists():
        exp_path = f"./basis_functions/{experiment}"
        if not Path(exp_path).exists():
            print(f"Error: Experiment '{experiment}' not found")
            return
    
    print(f"--- Processing {experiment} with complete integration chain ({direction}-direction) ---")
    
    # Initialize fitter with specified direction
    fitter = BasisFunctionPolynomialFitter(exp_path, direction=direction)
    
    # Generate all polynomial fits for second derivatives first
    print(f"\nGenerating polynomial fits for all basis functions (degree {degree})...")
    
    fit_results = []
    
    # Generate all fits
    for i in range(fitter.max_derivatives):
        result = fitter.fit_polynomial_to_basis(i, degree)
        fit_results.append(result)
    
    print(f"Generated fits for {len(fit_results)} basis functions")
    
    # Generate first derivative and basis function fits using the integration chain
    print(f"\nGenerating first derivative fits from second derivative polynomials...")
    
    first_deriv_results = []
    basis_func_results = []
    
    # Generate first derivative fits for all basis functions
    for i in range(len(fit_results)):
        # Get encoded features and first derivative data
        encoded_features = fitter.encoded[:, i] if i < fitter.encoded.shape[1] else fitter.encoded[:, 0]
        first_deriv_data = fitter.grad1[:, i].reshape(fitter.resolution, fitter.resolution)
        
        # Generate first derivative fit from second derivative fit
        first_result = fitter.fit_from_derivative(
            higher_order_fit=fit_results[i],
            target_data=first_deriv_data,
            encoded_features=encoded_features,
            basis_idx=i
        )
        first_deriv_results.append(first_result)
    
    print(f"Generated first derivative fits for {len(first_deriv_results)} basis functions")
    
    # Generate basis function fits if basis function data is available
    print(f"Generating basis function fits from first derivative polynomials...")
    
    for i in range(len(first_deriv_results)):
        # Get encoded features and basis function data
        encoded_features = fitter.encoded[:, i] if i < fitter.encoded.shape[1] else fitter.encoded[:, 0]
        basis_data = fitter.basis[:, i]  # Now in vector format
        
        # Generate basis function fit from first derivative fit
        basis_result = fitter.fit_from_derivative(
            higher_order_fit=first_deriv_results[i],
            target_data=basis_data,
            encoded_features=encoded_features,
            basis_idx=i
        )
        basis_func_results.append(basis_result)
    
    print(f"Generated basis function fits for {len(basis_func_results)} basis functions")
    
    # The integration chain has already been computed above, no need to repeat
    
    # Save analysis and coefficients using pre-computed fit results
    print(f"\nSaving polynomial coefficients and generating plots...")
    
    # Save and plot second derivatives
    fitter.save_polynomial_coefficients(fit_results, degree=degree, data_type='second_derivative')
    fitter.plot_all_basis_functions(fit_results, degree=degree, data_type='second_derivative')
    
    # Save and plot first derivatives
    fitter.save_polynomial_coefficients(first_deriv_results, degree=degree, data_type='first_derivative')
    fitter.plot_all_basis_functions(first_deriv_results, degree=degree, data_type='first_derivative')
    
    # Save and plot basis functions if available
    if basis_func_results:
        fitter.save_polynomial_coefficients(basis_func_results, degree=degree, data_type='basis_function')
        fitter.plot_all_basis_functions(basis_func_results, degree=degree, data_type='basis_function')
    
    print(f"\nResults saved for experiment: {experiment}")
    
    return {
        'second_derivatives': fit_results,
        'first_derivatives': first_deriv_results,
        'basis_functions': basis_func_results if basis_func_results else None
    }


if __name__ == "__main__":
    import argparse
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Polynomial fitting for MembraneNAM basis function derivatives")
    parser.add_argument("--exp_name", type=str, 
                       default='your_exp_name',
                       help="Name of the experiment (default: your_exp_name)")
    parser.add_argument("--degree", type=int, default=9,
                       help="Polynomial degree for fitting (default: 9)")
    parser.add_argument("--direction", type=str, choices=['x', 'y', 'both'], default='both',
                       help="Direction to process: x, y, or both (default: both)")
    
    args = parser.parse_args()
    
    print(f"Using experiment: {args.exp_name}")
    print(f"Using polynomial degree: {args.degree}")
    print(f"Processing direction(s): {args.direction}")
    
    # Process specified direction(s)
    directions_to_process = ['x', 'y'] if args.direction == 'both' else [args.direction]
    
    for direction in directions_to_process:
        print(f"\n{'='*60}")
        print(f"Processing {direction}-direction...")
        print(f"{'='*60}")
        main(degree=args.degree, experiment=args.exp_name, direction=direction)
