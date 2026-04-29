import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PrivacyConfig:
    epsilon: float = 1.0
    delta: float = 1e-5
    noise_multiplier: float = 1.0
    max_grad_norm: float = 1.0
    clip_gradients: bool = True
    add_noise: bool = True


class PrivacyEngine:
    def __init__(self, config: PrivacyConfig = None):
        self.config = config or PrivacyConfig()
        self.privacy_spent = 0.0
        
    def clip_gradients(self, model: nn.Module) -> float:
        if not self.config.clip_gradients:
            return 0.0
            
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        clip_coef = min(1.0, self.config.max_grad_norm / (total_norm + 1e-6))
        
        for param in model.parameters():
            if param.grad is not None:
                param.grad.data.mul_(clip_coef)
                
        return total_norm
    
    def add_noise_to_gradients(
        self, 
        model: nn.Module, 
        batch_size: int,
        noise_scale: Optional[float] = None
    ):
        if not self.config.add_noise:
            return
            
        noise_scale = noise_scale or self.config.noise_multiplier
        sigma = noise_scale * self.config.max_grad_norm / batch_size
        
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.normal(
                    mean=0,
                    std=sigma,
                    size=param.grad.shape,
                    device=param.grad.device
                )
                param.grad.data.add_(noise)
    
    def add_noise_to_parameters(
        self,
        model: nn.Module,
        noise_scale: Optional[float] = None
    ):
        if not self.config.add_noise:
            return
            
        noise_scale = noise_scale or self.config.noise_multiplier
        
        for param in model.parameters():
            noise = torch.normal(
                mean=0,
                std=noise_scale,
                size=param.data.shape,
                device=param.data.device
            )
            param.data.add_(noise)
    
    def compute_privacy_loss(
        self,
        num_steps: int,
        batch_size: int,
        dataset_size: int
    ) -> Tuple[float, float]:
        q = batch_size / dataset_size
        
        eps = num_steps * q * self.config.noise_multiplier * np.sqrt(2 * np.log(1.25 / self.config.delta))
        
        return eps, self.config.delta
    
    def apply_dp_update(
        self,
        model: nn.Module,
        batch_size: int,
        optimizer: torch.optim.Optimizer
    ):
        self.clip_gradients(model)
        self.add_noise_to_gradients(model, batch_size)
        optimizer.step()


class DifferentiallyPrivateSGD(torch.optim.SGD):
    def __init__(
        self,
        params,
        lr: float,
        privacy_engine: PrivacyEngine,
        momentum: float = 0,
        dampening: float = 0,
        weight_decay: float = 0,
        nesterov: bool = False
    ):
        super().__init__(params, lr, momentum, dampening, weight_decay, nesterov)
        self.privacy_engine = privacy_engine
        self.batch_size = None
        
    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        
    def step(self, closure=None):
        if self.batch_size is None:
            raise ValueError("Batch size must be set before calling step()")
            
        loss = None
        if closure is not None:
            loss = closure()
            
        self.privacy_engine.clip_gradients(
            self.param_groups[0]['params'][0].data.view(1, 1).requires_grad_(True)
        )
        
        for group in self.param_groups:
            params_with_grad = []
            d_p_list = []
            momentum_buffer_list = []
            
            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    d_p_list.append(p.grad)
                    
                    state = self.state[p]
                    if 'momentum_buffer' not in state:
                        momentum_buffer_list.append(None)
                    else:
                        momentum_buffer_list.append(state['momentum_buffer'])
            
            for i, param in enumerate(params_with_grad):
                d_p = d_p_list[i]
                
                if group['weight_decay'] != 0:
                    d_p = d_p.add(param, alpha=group['weight_decay'])
                    
                if group['momentum'] != 0:
                    buf = momentum_buffer_list[i]
                    if buf is None:
                        buf = torch.clone(d_p).detach()
                        momentum_buffer_list[i] = buf
                    else:
                        buf.mul_(group['momentum']).add_(d_p, alpha=1 - group['dampening'])
                    d_p = buf
                    
                param.add_(d_p, alpha=-group['lr'])
                
            for i, p in enumerate(params_with_grad):
                state = self.state[p]
                state['momentum_buffer'] = momentum_buffer_list[i]
                
        return loss


class SecureAggregation:
    @staticmethod
    def aggregate(
        client_updates: List[Dict[str, torch.Tensor]],
        weights: Optional[List[float]] = None,
        add_noise: bool = False,
        noise_scale: float = 0.01
    ) -> Dict[str, torch.Tensor]:
        if not client_updates:
            return {}
            
        num_clients = len(client_updates)
        weights = weights or [1.0 / num_clients] * num_clients
        
        aggregated = {}
        first_update = client_updates[0]
        
        for key in first_update.keys():
            params = []
            for i, update in enumerate(client_updates):
                if key in update:
                    params.append(update[key] * weights[i])
                    
            if params:
                aggregated[key] = sum(params)
                
                if add_noise:
                    noise = torch.normal(
                        mean=0,
                        std=noise_scale,
                        size=aggregated[key].shape,
                        device=aggregated[key].device
                    )
                    aggregated[key] = aggregated[key] + noise
                    
        return aggregated
    
    @staticmethod
    def federated_averaging(
        client_models: List[Dict[str, torch.Tensor]],
        client_data_sizes: List[int]
    ) -> Dict[str, torch.Tensor]:
        total_data = sum(client_data_sizes)
        weights = [size / total_data for size in client_data_sizes]
        
        return SecureAggregation.aggregate(client_models, weights)


class DataProtection:
    @staticmethod
    def add_gaussian_noise(
        data: torch.Tensor,
        epsilon: float,
        delta: float,
        sensitivity: float = 1.0
    ) -> torch.Tensor:
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
        noise = torch.normal(mean=0, std=sigma, size=data.shape, device=data.device)
        return data + noise
    
    @staticmethod
    def add_laplace_noise(
        data: torch.Tensor,
        epsilon: float,
        sensitivity: float = 1.0
    ) -> torch.Tensor:
        scale = sensitivity / epsilon
        noise = torch.from_numpy(
            np.random.laplace(0, scale, size=data.shape)
        ).float().to(data.device)
        return data + noise
    
    @staticmethod
    def clip_values(
        data: torch.Tensor,
        min_val: float = -1.0,
        max_val: float = 1.0
    ) -> torch.Tensor:
        return torch.clamp(data, min_val, max_val)
