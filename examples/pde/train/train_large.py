import os, sys
sys.path.append("../../../")
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from poly_nn.utils import *
from torch.autograd import grad
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_eps_preds(x, u_pred):
    """Calculate strain predictions from displacement predictions for large deformation."""
    tmp = torch.ones(x.shape[0], device=device)
    dux = grad(u_pred[:, 0], x, tmp, create_graph=True)[0]
    duy = grad(u_pred[:, 1], x, tmp, create_graph=True)[0]

    # For large deformation, return full gradient tensor
    return torch.stack((dux[:, 0], dux[:, 1],
                        duy[:, 0], duy[:, 1]), dim=1).reshape(-1, 2, 2)

def get_traction_preds(sig, n):
    """Calculate traction predictions from stress and normal vector."""
    # For large deformation, stress is in 2x2 tensor format
    t_x = sig[:, 0, 0] * n[0] + sig[:, 0, 1] * n[1]
    t_y = sig[:, 1, 0] * n[0] + sig[:, 1, 1] * n[1]
    return torch.stack((t_x, t_y), dim=1)

def get_predictions(problem):
    """Get model predictions for all required points in large deformation."""
    x_col, x_d, x_n = problem.x_col, problem.x_d, problem.x_n
    x_col_o, x_d_o, x_n_o = problem.x_col_original, problem.x_d_original, problem.x_n_original
    w = problem.w
    
    model = problem.model
    u_pred_col, u_pred_d, u_pred_n = None, None, None
    p_pred_col, p_pred_d, p_pred_n = None, None, None
    
    if not problem.regression:
        up_col = model(x_col)
        u_pred_col = problem.u_push_back(up_col[:, :2])
        p_pred_col = up_col[:, 2]

        up_d = [model(x) for x in x_d] if w['dirichlet'] > 0 else []
        u_pred_d = [problem.u_push_back(up[:, :2]) for up in up_d]
        p_pred_d = [up[:, 2] for up in up_d]

        up_n = [model(x) for x in x_n] if x_n is not None and w['neumann'] else []
        u_pred_n = [problem.u_push_back(up[:, :2]) for up in up_n]
        p_pred_n = [up[:, 2] for up in up_n]
    
    u_pred_fem = None
    if w["u_fem"] > 0:
        u_pred_fem = model(problem.x_fem)[:, :2]  # Only displacement components
    
    p_pred_fem = None
    if w.get("p_fem", 0) > 0:
        p_pred_fem = model(problem.x_fem)[:, 2] if model(problem.x_fem).shape[1] > 2 else None

    sig_pred_col = None
    eps_pred_col = None
    if w['col'] > 0:
        eps_pred_col = get_eps_preds(x_col_o, u_pred_col)
        sig_pred_col = materials(eps_pred_col, p_pred_col, large=True)

    return {
        "u_pred_col": u_pred_col,
        "u_pred_d": u_pred_d,
        "u_pred_n": u_pred_n,
        "u_pred_fem": u_pred_fem,
        "p_pred_col": p_pred_col,
        "p_pred_fem": p_pred_fem,
        "sig_pred_col": sig_pred_col,
        "eps_pred_col": eps_pred_col
    }

def compute_loss(problem, pred_dict, loss_fn):
    """Compute total loss and individual loss components for large deformation."""
    w = problem.w
    loss_tot = []
    spacing = 4

    # Collocation loss (PDE residual)
    loss_col = 0.
    loss_col_val = 0.
    if w['col'] > 0:
        div = BLM(problem.x_col_original, pred_dict["sig_pred_col"], large=True)
        loss_col = loss_fn(div, torch.zeros_like(div, device=device))
        loss_col_val = loss_fn(div[::spacing], torch.zeros_like(div[::spacing], device=device))
        loss_tot.append(loss_col * w['col'])

    # Neumann boundary conditions
    loss_nbc = 0.
    if w['neumann'] > 0:
        for i, nbc_label in enumerate(problem.nbc_labels):
            sig_pred_nbc = get_traction_preds(
                materials(get_eps_preds(problem.x_n_original[i], pred_dict["u_pred_n"][i]), large=True),
                problem.n_nbc[i]
            )
            loss_nbc = loss_fn(sig_pred_nbc, nbc_label)
            loss_tot.append(loss_nbc * w['neumann'])

    # Dirichlet boundary conditions
    loss_dbc = 0.
    if w['dirichlet'] > 0:
        for i, dbc_label in enumerate(problem.dbc_labels):
            loss_dbc = loss_fn(pred_dict["u_pred_d"][i], dbc_label)
            loss_tot.append(loss_dbc * w['dirichlet'])

    # FEM displacement loss
    loss_u_fem = 0.
    loss_u_fem_val = 0.
    if w['u_fem'] > 0.:
        loss_u_fem = loss_fn(pred_dict["u_pred_fem"], problem.u_fem)
        loss_u_fem_val = loss_fn(pred_dict["u_pred_fem"][::spacing], problem.u_fem[::spacing])
        loss_tot.append(loss_u_fem * w['u_fem'])

    # FEM pressure loss (specific to large deformation)
    loss_p = 0.
    if w.get('p_fem', 0) > 0 and pred_dict["p_pred_fem"] is not None:
        loss_p = loss_fn(pred_dict["p_pred_fem"], problem.p_fem.squeeze() if hasattr(problem, 'p_fem') else torch.zeros_like(pred_dict["p_pred_fem"]))
        loss_tot.append(loss_p * w['p_fem'])

    loss_tot = sum(loss_tot)
    return loss_tot, [loss_col, loss_nbc, loss_dbc, loss_u_fem, loss_p, loss_col_val, loss_u_fem_val]

def train_one_step(problem, iter, loss_fn, optim, scheduler):
    """Perform one training step for large deformation."""
    pred_dict = get_predictions(problem)
    loss_tot, loss_list = compute_loss(problem, pred_dict, loss_fn)
    
    optim.zero_grad()
    loss_tot.backward(retain_graph=True)
    optim.step()

    if optim.param_groups[0]["lr"] >= 5e-6:
        scheduler.step()
    loss_list = [x if type(x) == float else x.item() for x in loss_list]
    return loss_tot.item(), loss_list

def train_stage_1(problem, stage_config):
    """
    Train Stage 1 for large deformation: Focus on fitting FEM data (col=0, u_fem=1)
    This stage learns the underlying physics from reference solutions.
    Simplified for regression-only training with validation loss tracking.
    """
    # Set stage-specific weights
    original_w = problem.w.copy()
    problem.w.update(stage_config['w'])
    
    # Set stage-specific learning rate
    original_lr = problem.lr
    problem.lr = stage_config['lr']
    
    # Setup optimizer and scheduler for this stage
    model = problem.model
    loss_fn = F.mse_loss
    optim = torch.optim.Adam(params=model.parameters(), lr=problem.lr)
    scheduler = StepLR(optim, step_size=2000, gamma=0.75)

    print("# iters\t\ttotal_loss\tu_fem_loss\tval_loss")
    
    stage_loss_history = []
    
    try:
        for iter in range(stage_config['n_iter']):
            # ===== GET FEM PREDICTIONS =====
            u_pred_fem = model(problem.x_fem)[:, :2]  # Only displacement components

            # ===== COMPUTE FEM LOSS =====
            loss_u_fem = loss_fn(u_pred_fem, problem.u_fem)
            loss_tot_scalar = loss_u_fem * problem.w['u_fem']
            
            # ===== COMPUTE VALIDATION LOSS =====
            with torch.no_grad():
                u_pred_fem_val = model(problem.x_fem_val)[:, :2]
                loss_u_fem_val = loss_fn(u_pred_fem_val, problem.u_fem_val)
            
            # ===== OPTIMIZATION STEP =====
            optim.zero_grad()
            loss_tot_scalar.backward()
            optim.step()

            if optim.param_groups[0]["lr"] >= 1e-9:
                scheduler.step()
            
            # Convert to float for storage
            loss_tot_item = loss_tot_scalar.item()
            loss_u_fem_item = loss_u_fem.item()
            loss_u_fem_val_item = loss_u_fem_val.item()
            
            # Record loss history (including validation loss)
            stage_loss_history.append([loss_tot_item, loss_u_fem_item, loss_u_fem_val_item])
            
            # Print progress
            loss_msg = "%d\t\t%.7E\t%.7E\t%.7E" % (iter, loss_tot_item, loss_u_fem_item, loss_u_fem_val_item)
            if not iter % 10:
                print(loss_msg)

    except KeyboardInterrupt:
        print("Stage 1 training interrupted by user")
    
    # Restore original settings
    problem.w = original_w
    problem.lr = original_lr
    
    # Update problem's loss history
    problem.loss_history.extend(stage_loss_history)
    
    return stage_loss_history

def train_stage_2(problem, stage_config):
    """
    Train Stage 2 for large deformation: Focus on physics consistency (col=1, u_fem=1)
    This stage enforces PDE constraints while maintaining FEM accuracy.
    Simplified for collocation + FEM loss only.
    """
    # Set stage-specific weights
    original_w = problem.w.copy()
    problem.w.update(stage_config['w'])
    
    # Set stage-specific learning rate
    original_lr = problem.lr
    problem.lr = stage_config['lr']
    
    # Setup optimizer and scheduler for this stage
    model = problem.model
    loss_fn = F.mse_loss
    optim = torch.optim.Adam(params=model.parameters(), lr=problem.lr)
    scheduler = StepLR(optim, step_size=2000, gamma=0.75)

    print("# iters\t\ttotal_loss\tbalance_loss\tu_fem_loss\tval_loss")
    
    stage_loss_history = []
    
    try:
        for iter in range(stage_config['n_iter']):
            # ===== GET PREDICTIONS =====
            x_col_o = problem.x_col_original
            w = problem.w
            
            # Collocation predictions (for physics loss)
            u_pred_col = problem.u_push_back(model(problem.x_col)[:, :2])
            
            # Calculate strain and stress predictions
            eps_pred_col = get_eps_preds(x_col_o, u_pred_col)
            sig_pred_col = materials(eps_pred_col, large=True, p=problem.p)
            
            # FEM predictions (use full FEM dataset)
            u_pred_fem = model(problem.x_fem_full)[:, :2]

            # ===== COMPUTE LOSS =====
            loss_tot = []

            # Collocation loss (PDE residual)
            div = BLM(x_col_o, sig_pred_col, large=True)
            loss_col = loss_fn(div, torch.zeros_like(div, device=device))
            loss_tot.append(loss_col * w['col'])

            # FEM loss (use full FEM dataset)
            loss_u_fem = loss_fn(u_pred_fem, problem.u_fem_full)
            loss_tot.append(loss_u_fem * w['u_fem'])

            loss_tot_scalar = sum(loss_tot)
            
            # ===== COMPUTE VALIDATION LOSS (Collocation Residual) =====
            # Note: No torch.no_grad() here because gradient computation is needed for strain/stress calculation
            # Validation collocation predictions
            u_pred_col_val = problem.u_push_back(model(problem.x_col_val)[:, :2])
            eps_pred_col_val = get_eps_preds(problem.x_col_val_original, u_pred_col_val)
            sig_pred_col_val = materials(eps_pred_col_val, large=True, p=problem.p_val)
            
            # Validation collocation residual loss
            div_val = BLM(problem.x_col_val_original, sig_pred_col_val, large=True)
            loss_col_val = loss_fn(div_val, torch.zeros_like(div_val, device=device))
            
            # ===== OPTIMIZATION STEP =====
            optim.zero_grad()
            loss_tot_scalar.backward(retain_graph=True)
            optim.step()

            if optim.param_groups[0]["lr"] >= 1e-9:
                scheduler.step()
            
            # Convert tensors to floats for storage
            loss_tot_item = loss_tot_scalar.item()
            loss_col_item = loss_col.item()
            loss_u_fem_item = loss_u_fem.item()
            loss_col_val_item = loss_col_val.item()
            
            # Refresh training set periodically
            if (iter + 1) % 2000 == 0:
                problem.new_training_set()
            
            # Record loss history (simplified format)
            stage_loss_history.append([loss_tot_item, loss_col_item, 
                                       loss_u_fem_item, loss_col_val_item])
            
            # Print progress
            loss_msg = "%d\t\t%.7E\t%.7E\t%.7E\t%.7E" % (iter, loss_tot_item, loss_col_item, 
                                                         loss_u_fem_item, loss_col_val_item)
            if not iter % 10:
                print(loss_msg)

    except KeyboardInterrupt:
        print("Stage 2 training interrupted by user")
    
    # Restore original settings
    problem.w = original_w
    problem.lr = original_lr
    
    # Update problem's loss history
    problem.loss_history.extend(stage_loss_history)
    
    return stage_loss_history

def train_two_stage(problem, training_schedule):
    """
    Execute two-stage training strategy for large deformation.
    
    Args:
        problem: The membrane problem instance  
        training_schedule: Dict containing stage_1 and stage_2 configurations
    
    Returns:
        Dict containing loss histories for both stages
    """
    total_loss_history = {
        'stage_1': [],
        'stage_2': []
    }
    
    # Stage 1: Data fitting
    if 'stage_1' in training_schedule:
        print("\n=== STAGE 1: Data Fitting ===")
        stage_1_history = train_stage_1(problem, training_schedule['stage_1'])
        total_loss_history['stage_1'] = stage_1_history
        problem.loss_history.extend(stage_1_history)
    
    # Stage 2: Physics enforcement
    if 'stage_2' in training_schedule:
        print("\n=== STAGE 2: Physics Enforcement ===")
        stage_2_history = train_stage_2(problem, training_schedule['stage_2'])
        total_loss_history['stage_2'] = stage_2_history
        problem.loss_history.extend(stage_2_history)
    
    return total_loss_history

def train(problem):
    """
    Legacy single-stage training function for backward compatibility.
    """
    model = problem.model
    loss_fn = F.mse_loss
    optim = torch.optim.Adam(params=model.parameters(), lr=problem.lr)
    scheduler = StepLR(optim, step_size=2000, gamma=0.75)

    print("# iters\t\ttotal_loss\tbalance_loss\tneumann_loss\tdirichlet_loss\tu_fem_loss\tp_loss")
    
    try:
        for iter in range(problem.n_iter):
            loss_tot, loss_list = train_one_step(problem, iter, loss_fn, optim, scheduler)
            
            if (iter + 1) % 2000 == 0:
                problem.new_training_set()
            
            problem.loss_history.append([loss_tot] + loss_list)
            
            loss_msg = "%d\t\t%.7E\t%.7E\t%.7E\t%.7E\t%.7E\t%.7E" % \
                       (iter, loss_tot, loss_list[0], loss_list[1], loss_list[2],
                        loss_list[3], loss_list[4])
            if not iter % 10:
                print(loss_msg)

    except KeyboardInterrupt:
        pass
