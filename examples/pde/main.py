import os
import sys
import json
import time
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt

# Import the appropriate modules
from membrane import Membrane
from membrane_large import Membrane as MembraneLarge

def load_config(config_path):
    """Load configuration from JSON file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Train membrane model')
    parser.add_argument('--problem', type=str, choices=['small', 'finite'], default='small',
                       help='Problem type: small deformation or finite deformation')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')

    args = parser.parse_args()

    # Load configuration
    try:
        if os.path.exists(args.config) and os.path.getsize(args.config) > 0:
            config = load_config(args.config)
            print(f"Loaded config from {args.config}")
        else:
            raise FileNotFoundError(f"Config file {args.config} not found or empty")
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)

    # Check if stage_2 exists for two-stage trainin
    has_stage_2 = "stage_2" in config["training_schedule"]

    print(f"Training {args.problem} deformation model with {config['model']}")
    print(f"Experiment name: {config['name']}")
    print(f"Training stages: {'2-stage' if has_stage_2 else '1-stage'}")
    
    total_start_time = time.time()
    
    # Train each stage
    stages_to_train = ["stage_1"] + (["stage_2"] if has_stage_2 else [])
    
    for stage_idx, stage_name in enumerate(stages_to_train, 1):
        stage_config = config["training_schedule"][stage_name]
        
        # Check if stage is suppressed (n_iter = -1)
        if stage_config['n_iter'] == -1:
            print(f"\n=== {stage_name.upper()} SUPPRESSED ===")
            print("Stage suppressed (n_iter = -1), skipping training")
            continue
            
        print(f"\n=== Training {stage_name.upper()} ===")
        print(f"Iterations: {stage_config['n_iter']}, LR: {stage_config['lr']}")
        print(f"Weights: {stage_config['w']}")
        
        # Create the appropriate problem instance for this stage
        stage_start_time = time.time()
        
        # Get split_ratio from stage config, default to 0.8 if not present
        split_ratio = stage_config.get("split_ratio", 0.8)
        
        if args.problem == "small":
            problem = Membrane(config, stage_config)
        elif args.problem == "finite":
            problem = MembraneLarge(config, stage_config)
        else:
            raise ValueError(f"Unknown problem type: {args.problem}")
        
        # Handle model loading (pretrained model or previous stage)
        model_loaded = False
        
        # First, check for pretrained model in stage config
        if "pretrained_model" in stage_config and stage_config["pretrained_model"] is not None:
            pretrained_path = f"./model_output/{stage_config['pretrained_model']}"
            if os.path.exists(pretrained_path):
                problem.model.load_state_dict(torch.load(pretrained_path, map_location=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")))
                print(f"Loaded pretrained model: {pretrained_path}")
                model_loaded = True
            else:
                print(f"Warning: Pretrained model not found at {pretrained_path}")
        
        # If no pretrained model, load from previous stage if this is stage 2 or later
        if not model_loaded and stage_idx > 1:
            prev_stage_path = f"./model_output/{config['name']}/stage_{stage_idx-1}/model.pt"
            if os.path.exists(prev_stage_path):
                problem.model.load_state_dict(torch.load(prev_stage_path, map_location=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")))
                print(f"Loaded model from previous stage: {prev_stage_path}")
            else:
                print(f"Warning: Previous stage model not found at {prev_stage_path}")
        
        # Train the model for this stage
        if args.problem == "small":
            # Use new modular training for small deformation
            if stage_name == "stage_1":
                from train.train import train_stage_1
                train_stage_1(problem, stage_config)
            elif stage_name == "stage_2":
                from train.train import train_stage_2
                train_stage_2(problem, stage_config)
        else:
            # Use new modular training for finite deformation
            if stage_name == "stage_1":
                from train.train_large import train_stage_1
                train_stage_1(problem, stage_config)
            elif stage_name == "stage_2":
                from train.train_large import train_stage_2
                train_stage_2(problem, stage_config)
            
        stage_end_time = time.time()
        
        print(f"{stage_name.upper()} training time: {stage_end_time - stage_start_time:.2f}s")

        # Save the model after this stage if requested
        if config["save"]:
            save_stage_results(problem, config["name"], stage_idx)
            print(f"Stage {stage_idx} results saved to ./model_output/{config['name']}/stage_{stage_idx}/")
    
    total_end_time = time.time()
    print(f"\nTotal training time: {total_end_time - total_start_time:.2f}s")
    
    # Save the input config file with experiment results
    if config["save"]:
        save_experiment_config(config, args.config)
        print(f"Experiment config saved to ./model_output/{config['name']}/config.json")

def save_stage_results(problem, experiment_name, stage_num):
    """Save the trained model, loss history, and create plots for a specific stage."""
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Define paths
    base_dir = "./model_output"
    stage_dir = f"{base_dir}/{experiment_name}/stage_{stage_num}"
    
    # Create directory
    os.makedirs(stage_dir, exist_ok=True)

    # Save model state dict
    torch.save(problem.model.state_dict(), f"{stage_dir}/model.pt")
    
    # Save loss history data
    np.savetxt(f"{stage_dir}/loss_history_data.txt", problem.loss_history)

    # # Create and save loss plot
    # plt.figure(figsize=(10, 6))
    # loss_array = np.array(problem.loss_history)
    
    # # Plot different loss components
    # plt.plot(loss_array[:, 0], label='total')
    # plt.plot(loss_array[:, 1], label='balance')
    # plt.plot(loss_array[:, 2], label='neumann')
    # plt.plot(loss_array[:, 3], label='dirichlet')
    
    # # Add additional loss components based on what's available
    # if loss_array.shape[1] > 4:
    #     plt.plot(loss_array[:, 4], label='u_fem' if 'u_fem' in problem.w else 'additional_1')
    # if loss_array.shape[1] > 5:
    #     plt.plot(loss_array[:, 5], label='p_fem' if 'p_fem' in problem.w else 'additional_2')
    
    # plt.xlabel('Iteration')
    # plt.ylabel('Loss')
    # plt.title(f'Training Loss - Stage {stage_num}')
    # plt.legend()
    # plt.yscale('log')
    # plt.grid(True)
    # plt.savefig(f"{stage_dir}/loss_history_plot.png", dpi=300, bbox_inches='tight')
    # plt.close()  # Close the figure to free memory

def save_experiment_config(config, original_config_path):
    """Save a copy of the input config file with the experiment results."""

    # Define experiment directory
    experiment_dir = f"./model_output/{config['name']}"
    
    # Create directory if it doesn't exist
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Save the config as JSON
    config_save_path = f"{experiment_dir}/config.json"
    with open(config_save_path, 'w') as f:
        json.dump(config, f, indent=4)

if __name__ == "__main__":
    main()
