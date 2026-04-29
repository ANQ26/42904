import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
from collections import defaultdict

from .models import RecommendationModel, LearningStateModel
from .privacy import SecureAggregation, PrivacyConfig


@dataclass
class ServerConfig:
    num_rounds: int = 10
    num_clients_per_round: int = 5
    learning_rate: float = 0.01
    secure_aggregation: bool = True
    noise_scale: float = 0.001


class FederatedServer:
    def __init__(
        self,
        model: nn.Module,
        config: ServerConfig = None,
        privacy_config: PrivacyConfig = None
    ):
        self.global_model = model
        self.config = config or ServerConfig()
        self.privacy_config = privacy_config or PrivacyConfig()
        
        self.client_models = {}
        self.client_data_sizes = {}
        self.round_history = []
        self.current_round = 0
        
    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        return {
            name: param.clone().detach().cpu()
            for name, param in self.global_model.named_parameters()
        }
    
    def set_global_weights(self, weights: Dict[str, torch.Tensor]):
        with torch.no_grad():
            for name, param in self.global_model.named_parameters():
                if name in weights:
                    param.data.copy_(weights[name])
    
    def register_client(
        self,
        client_id: int,
        data_size: int
    ):
        self.client_data_sizes[client_id] = data_size
    
    def select_clients_for_round(
        self,
        available_clients: List[int]
    ) -> List[int]:
        if len(available_clients) <= self.config.num_clients_per_round:
            return available_clients
            
        selected = np.random.choice(
            available_clients,
            size=self.config.num_clients_per_round,
            replace=False
        )
        
        return list(selected)
    
    def aggregate_updates(
        self,
        client_updates: Dict[int, Dict[str, torch.Tensor]],
        client_weights: Dict[int, float] = None
    ) -> Dict[str, torch.Tensor]:
        if not client_updates:
            return self.get_global_weights()
            
        updates_list = []
        weights_list = []
        
        for client_id, update in client_updates.items():
            updates_list.append(update)
            if client_weights and client_id in client_weights:
                weights_list.append(client_weights[client_id])
            elif client_id in self.client_data_sizes:
                weights_list.append(self.client_data_sizes[client_id])
            else:
                weights_list.append(1.0)
                
        total_weight = sum(weights_list)
        normalized_weights = [w / total_weight for w in weights_list]
        
        if self.config.secure_aggregation:
            aggregated = SecureAggregation.federated_averaging(
                updates_list,
                [int(w * total_weight) for w in normalized_weights]
            )
            
            if self.config.noise_scale > 0:
                for key in aggregated:
                    noise = torch.normal(
                        mean=0,
                        std=self.config.noise_scale,
                        size=aggregated[key].shape
                    )
                    aggregated[key] = aggregated[key] + noise
        else:
            aggregated = SecureAggregation.aggregate(
                updates_list,
                normalized_weights
            )
            
        return aggregated
    
    def update_global_model(self, aggregated_weights: Dict[str, torch.Tensor]):
        self.set_global_weights(aggregated_weights)
    
    def run_one_round(
        self,
        available_clients: List[int],
        client_update_callback: callable
    ) -> Dict[str, Any]:
        self.current_round += 1
        
        selected_clients = self.select_clients_for_round(available_clients)
        
        global_weights = self.get_global_weights()
        
        client_updates = {}
        client_losses = {}
        
        for client_id in selected_clients:
            updated_weights, sample_count, avg_loss = client_update_callback(
                client_id, global_weights
            )
            
            client_updates[client_id] = updated_weights
            client_losses[client_id] = avg_loss
            self.client_data_sizes[client_id] = sample_count
            
        aggregated_weights = self.aggregate_updates(client_updates)
        
        self.update_global_model(aggregated_weights)
        
        round_stats = {
            "round": self.current_round,
            "num_clients": len(selected_clients),
            "client_ids": selected_clients,
            "avg_loss": np.mean(list(client_losses.values())),
            "client_losses": client_losses
        }
        
        self.round_history.append(round_stats)
        
        return round_stats
    
    def run_full_training(
        self,
        available_clients: List[int],
        client_update_callback: callable,
        num_rounds: int = None
    ) -> List[Dict]:
        num_rounds = num_rounds or self.config.num_rounds
        
        training_history = []
        
        for _ in range(num_rounds):
            round_stats = self.run_one_round(
                available_clients,
                client_update_callback
            )
            training_history.append(round_stats)
            
            print(f"Round {round_stats['round']}: Avg Loss = {round_stats['avg_loss']:.4f}")
            
        return training_history
    
    def evaluate_global_model(
        self,
        test_data: Dict[int, Tuple[np.ndarray, np.ndarray]],
        eval_callback: callable
    ) -> Dict[str, float]:
        global_weights = self.get_global_weights()
        
        all_accuracies = []
        client_results = {}
        
        for client_id, (features, labels) in test_data.items():
            accuracy = eval_callback(client_id, global_weights, features, labels)
            all_accuracies.append(accuracy)
            client_results[client_id] = accuracy
            
        return {
            "global_accuracy": np.mean(all_accuracies),
            "client_accuracies": client_results,
            "std_accuracy": np.std(all_accuracies)
        }
    
    def get_training_summary(self) -> Dict[str, Any]:
        if not self.round_history:
            return {"message": "No training rounds completed"}
            
        losses = [r["avg_loss"] for r in self.round_history]
        
        return {
            "total_rounds": self.current_round,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "loss_reduction": losses[0] - losses[-1],
            "best_round": np.argmin(losses) + 1,
            "best_loss": np.min(losses),
            "rounds": self.round_history
        }
