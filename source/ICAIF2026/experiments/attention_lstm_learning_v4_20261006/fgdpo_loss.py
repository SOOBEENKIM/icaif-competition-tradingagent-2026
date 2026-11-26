# Copyright (c) 2026 Rahul Kenneth Fernandes. MIT: UPSTREAM_LICENSE
# Official function bodies unchanged; registry decorators omitted.
import torch
from torch import Tensor
from torch.nn.functional import softmax, softplus

def sample_covariance(returns: Tensor, unbiased: bool = True):
    """
    Calculate covariance matrix for the given returns matrix.
    
    Args:
        returns (Tensor): (B, T, N) Output (future) window of raw returns.
        unbiased (bool): Use Bessels correction with True or MLE for False.
            Default = True.
    
    Returns:
        cov (Tensor): sample covariance per batch -> (B, N, N)
    """
    B, T, N = returns.shape
    mean = returns.mean(dim=1, keepdim=True)  # (B, 1, N)
    X = returns - mean  # (B, T, N)
    # cov = X^T X / (T-1) if unbiased else / T
    denom = (T - 1) if unbiased and T > 1 else T
    cov = X.transpose(1, 2).bmm(X) / float(max(denom, 1))
    return cov

def shrinkage_covariance_torch(cov: Tensor, shrink: float = 0.1) -> Tensor:
    """
    Linear shrinkage toward scaled identity:
      cov_shrunk = (1 - shrink) * cov + shrink * (trace(cov)/N) * I
    
    Args:
        cov (Tensor): covariance matrix (B, N, N).
    
    Returns:
        Tensor: Linear skrunk covaraince matrix.
    """
    B, N, _ = cov.shape
    # trace per batch (B,1)
    trace = cov.diagonal(dim1=1, dim2=2).sum(dim=1, keepdim=True)  # (B,1)
    scale = trace / float(N)                                       # (B,1)
    I = torch.eye(N, device=cov.device, dtype=cov.dtype).unsqueeze(0)  # (1,N,N)
    # broadcast scale to (B,1,1)
    scale = scale.view(B, 1, 1)
    return (1.0 - shrink) * cov + shrink * scale * I

def risk_parity_regularizer(
    weights: Tensor,
    returns: Tensor,
    shrink: float = 0.1,
    use_shrink: bool = True,
    shrink_clip: tuple = (0.0, 0.9),
    eps: float = 1e-8,
    scale_invariant: bool = True
) -> Tensor:
    """
    Differentiable Risk-Parity regularizer with optional linear shrinkage.

    Args:
        weights (Tensor): (B, N) Portfolio allocation weights (normalized).
        returns (Tensor): (B, T, N) Output (future) window of raw returns to calculate the loss term on.
        shrink (float): in [0,1] shrinkage intensity. Default = 0.1.
        use_shrink (bool): whether to apply shrinkage. Default = True.
        shrink_clip (tuple): allowed range for shrink (safety). Default = (0.0, 0.9).
        eps (float): Epsilon value to avoid divide by zero errors for numerical stability.
            Default = 1e-8.
        scale_invariant (bool)L if True divide squared-deviation by 
            sigma2^2 to be scale-invariant. Default = True.

    Returns:
        Tensor: Batch mean risk contribution.
    """
    B, T, N = returns.shape

    cov = sample_covariance(returns, unbiased=True)  # (B, N, N)

    # Optional linear shrinkage (applied per-batch)
    if use_shrink:
        # safety: clip shrink to reasonable range
        shrink = float(shrink)
        low, high = float(shrink_clip[0]), float(shrink_clip[1])
        shrink = max(low, min(high, shrink))
        cov = shrinkage_covariance_torch(cov, shrink=shrink)

    # Portfolio variance and marginal contributions
    w_col = weights.unsqueeze(2)  # (B, N, 1)
    sigma2 = (w_col.transpose(1,2).bmm(cov).bmm(w_col)).squeeze(-1).squeeze(-1)  # (B,)
    # guard against zero variance
    sigma2 = sigma2.clamp(min=eps)

    mcontrib = cov.bmm(w_col).squeeze(-1)  # (B, N)
    rc = weights * mcontrib                # (B, N)

    # target equal contribution
    target = sigma2.unsqueeze(1) / float(N)  # (B, 1)

    # squared deviations summed per batch
    loss_per_batch = ((rc - target)**2).sum(dim=1)  # (B,)

    # scale-invariant normalization
    if scale_invariant:
        scaled = loss_per_batch / (sigma2**2 + eps)
    else:
        scaled = loss_per_batch

    return scaled.mean()

def smooth_omega_objective(
    pf_returns: Tensor,
    theta: float = 0.0,
    beta: float = 10.0,
    eps: float = 1e-8,
    use_log_loss: bool = True,
    cap_omega: float | None = None,
    **kwargs
) -> Tensor:
    """
    Smooth Omega objective (LOSS TO MINIMIZE).

    Can be used as:
      - primary objective: loss = smooth_omega_objective(...)
      - regularizer: loss += lambda * smooth_omega_objective(...)

    Args:
        pf_returns (Tensor): (B, T_out) Portfolio returns calculated by 
            weights * returns of all stocks.
        theta (float): threshold for omega ration (same units as returns). Default = 0.0.
        beta (float) softplus sharpness (>0).
        eps (float): Epsilon value to avoid divide by zero errors for numerical stability.
            Default = 1e-8.

        cap_omega (bool | None) optional cap to limit extreme ratios. Default = None.

    Returns:
        Tensor: Batch mean smooth omega objective.
    """
    # smoothed positive / negative parts
    pos = softplus(pf_returns - theta, beta=beta)      # (R - theta)_+
    neg = softplus(theta - pf_returns, beta=beta)      # (theta - R)_+

    # expectations over time
    pos_mean = pos.mean(dim=1)
    neg_mean = neg.mean(dim=1)

    # omega per batch
    omega = pos_mean / (neg_mean + eps)

    if cap_omega is not None:
        omega = torch.clamp(omega, max=float(cap_omega))

    # loss per batch
    if use_log_loss:
        # canonical loss: -log(Omega)
        loss_per_batch = torch.log(omega + eps)
    else:
        loss_per_batch = omega

    return -loss_per_batch.mean()

def smooth_rockafellar_cvar_regularizer(
    pf_returns: torch.Tensor,
    alpha: float = 0.05,
    temp: float = 1e-2, # In R&U, temp controls the Softplus "smoothness"
    eps: float = 1e-8,
    normalize_by_port_std: bool = True,
    port_std_floor: float = 1e-3,
    **kwargs
) -> torch.Tensor:
    """
    Differentiable CVaR using the Rockafellar & Uryasev formula. 
    Uses alpha tail risk to get average of 5% (Default) worst case scenarios.
    
    Args:
        pf_returns (Tensor): (B, T_out) Portfolio returns calculated by 
            weights * returns of all stocks.
        alpha (float): alpha tail fraction (0 < alpha <= 1). Default = 0.05.
        temp (float): Temperature for the log-sum-exp smoothing. Higher -> closer to true max.
            smaller temp -> more concentrated on worst losses.
        eps (float): Epsilon value to avoid divide by zero errors for numerical stability.
            Default = 1e-8.
        scale_by_std (bool) whether to standardize losses per batch for numeric stability. 
            Default = true.
        normalize_by_port_std (bool): Normalize by portfolio standard deviation to make it a 
            'Tail Ratio' to convert CVaR into a unitless ratio.
        port_std_floor (float): Minimum floor clamp and portfolio standard deviation.
            
    Returns: 
        Tensor: Batch mean differentiable Rockafellar & Uryasev CVaR regularizer term
    """
    # Calculate Portfolio Returns and Losses
    # port: (B, T), losses: (B, T)
    losses = -pf_returns 

    # Estimate VaR (zeta) for the batch
    # We take the (1-alpha) quantile of the losses as our starting point for zeta
    # This is the "threshold" where the tail begins.
    with torch.no_grad():
        zeta = torch.quantile(losses, 1 - alpha, dim=1, keepdim=True) # (B, 1)

    # Rockafellar & Uryasev Formula
    # Instead of max(0, losses - zeta), we use Softplus for a smooth gradient.
    # soft_excess = temp * log(1 + exp((losses - zeta) / temp))
    excess_losses = (losses - zeta)
    soft_excess = softplus(excess_losses, beta=1/temp)
    
    # CVaR = zeta + (1 / alpha) * Average(excess_losses)
    # (B,)
    approx_cvar = zeta.squeeze(1) + (1.0 / alpha) * soft_excess.mean(dim=1)

    # Normalization (The 'Tail Ratio')
    if normalize_by_port_std:
        port_std = pf_returns.std(dim=1)
        port_std = torch.clamp(port_std, min=port_std_floor)
        # Final value is dimensionless: how many STDs is the average tail loss?
        approx_cvar = approx_cvar / (port_std + eps)

    return approx_cvar.mean()

def custom_loss_11(
    weights: Tensor, all_returns: Tensor, pf_returns: Tensor,
    cvar_lambda: float, risk_p_lambda: float
) -> Tensor:
    """Combines smooth Omega ratio, smooth CVaR and risk parity.

    Args:
        weights (Tensor): Portfolio weights (B, N).
        all_returns (Tensor): Asset returns (B, T_out, N).
        pf_returns (Tensor): Portfolio returns (B, T_out).
        cvar_lambda (float): Weight for CVaR term.
        risk_p_lambda (float): Weight for risk parity term.

    Returns:
        Tensor: loss = smooth_omega + cvar_lambda * smooth_CVaR +
                risk_p_lambda * risk_parity.
    """
    ### BEST!
    omega = smooth_omega_objective(pf_returns)
    cvar = smooth_rockafellar_cvar_regularizer(pf_returns)
    risk_parity = risk_parity_regularizer(weights, all_returns)

    # print('Omega:', omega)
    # print('CVaR:', cvar* cvar_lambda)
    # print('RP:', risk_parity* risk_p_lambda)
    loss = omega + \
        (cvar_lambda * cvar) + \
            (risk_p_lambda * risk_parity)
    return loss
