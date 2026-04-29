import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
from copy import deepcopy

from .models import RecommendationModel, LearningStateModel
from .privacy import PrivacyEngine, PrivacyConfig, DataProtection


@dataclass
class ClientConfig:
    learning_rate: float = 0.01
    epochs_per_round: int = 3
    batch_size: int = 32
    weight_decay: float = 0.001
    device: str = "cpu"
    privacy_enabled: bool = True


class FederatedClient:
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        config: ClientConfig = None,
        privacy_config: PrivacyConfig = None
    ):
        self.client_id = client_id
        self.model = model
        self.config = config or ClientConfig()
        self.privacy_config = privacy_config or PrivacyConfig()
        self.privacy_engine = PrivacyEngine(self.privacy_config)
        
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        self.train_data = None
        self.train_labels = None
        self.sample_count = 0
        
    def load_data(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        protect_privacy: bool = True
    ):
        if protect_privacy and self.config.privacy_enabled:
            features = DataProtection.clip_values(torch.tensor(features)).numpy()
            
        self.train_data = features
        self.train_labels = labels
        self.sample_count = len(features)
        
    def get_model_weights(self) -> Dict[str, torch.Tensor]:
        return {
            name: param.clone().detach().cpu()
            for name, param in self.model.named_parameters()
        }
    
    def set_model_weights(self, weights: Dict[str, torch.Tensor]):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in weights:
                    param.data.copy_(weights[name].to(self.device))
    
    def train_local_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            if len(batch) == 2:
                features, labels = batch
                features = features.to(self.device)
                labels = labels.to(self.device).float()
                
                self.optimizer.zero_grad()
                
                if isinstance(self.model, RecommendationModel):
                    student_ids = features[:, 0].long()
                    item_ids = features[:, 1].long()
                    knowledge_ids = features[:, 2].long()
                    outputs = self.model(student_ids, item_ids, knowledge_ids)
                else:
                    outputs = self.model(features)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                        
                loss = F.binary_cross_entropy(outputs, labels.unsqueeze(1))
                
            else:
                sequence, knowledge_target, labels = batch
                sequence = sequence.to(self.device)
                knowledge_target = knowledge_target.to(self.device)
                labels = labels.to(self.device).float()
                
                self.optimizer.zero_grad()
                
                mastery, difficulty, outputs = self.model(sequence, knowledge_target)
                loss = F.binary_cross_entropy(outputs, labels.unsqueeze(1))
                
            loss.backward()
            
            if self.config.privacy_enabled:
                batch_size = len(features) if len(batch) == 2 else len(sequence)
                self.privacy_engine.apply_dp_update(
                    self.model, batch_size, self.optimizer
                )
            else:
                self.optimizer.step()
                
            total_loss += loss.item()
            num_batches += 1
            
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def train_local(self) -> Tuple[Dict[str, torch.Tensor], int, float]:
        if self.train_data is None:
            raise ValueError("No training data loaded")
            
        if len(self.train_data.shape) == 3:
            sequences = torch.tensor(self.train_data, dtype=torch.float32)
            knowledge_targets = torch.ones(
                (len(sequences), self.model.num_knowledge_points),
                dtype=torch.float32
            )
            labels = torch.tensor(self.train_labels, dtype=torch.float32)
            dataset = TensorDataset(sequences, knowledge_targets, labels)
        else:
            features = torch.tensor(self.train_data, dtype=torch.float32)
            labels = torch.tensor(self.train_labels, dtype=torch.float32)
            dataset = TensorDataset(features, labels)
            
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        avg_loss = 0.0
        for epoch in range(self.config.epochs_per_round):
            epoch_loss = self.train_local_epoch(dataloader)
            avg_loss += epoch_loss
            
        avg_loss /= self.config.epochs_per_round
        
        updated_weights = self.get_model_weights()
        
        if self.config.privacy_enabled and self.privacy_config.add_noise:
            self.privacy_engine.add_noise_to_parameters(
                self.model,
                noise_scale=self.privacy_config.noise_multiplier * 0.1
            )
            
        return updated_weights, self.sample_count, avg_loss
    
    def evaluate(
        self,
        test_features: np.ndarray,
        test_labels: np.ndarray
    ) -> Dict[str, float]:
        self.model.eval()
        
        with torch.no_grad():
            if len(test_features.shape) == 3:
                sequences = torch.tensor(test_features, dtype=torch.float32).to(self.device)
                knowledge_targets = torch.ones(
                    (len(sequences), self.model.num_knowledge_points),
                    dtype=torch.float32
                ).to(self.device)
                labels = torch.tensor(test_labels, dtype=torch.float32).to(self.device)
                
                mastery, difficulty, outputs = self.model(sequences, knowledge_targets)
                predictions = (outputs > 0.5).float()
                
            else:
                features = torch.tensor(test_features, dtype=torch.float32).to(self.device)
                labels = torch.tensor(test_labels, dtype=torch.float32).to(self.device)
                
                if isinstance(self.model, RecommendationModel):
                    student_ids = features[:, 0].long()
                    item_ids = features[:, 1].long()
                    knowledge_ids = features[:, 2].long()
                    outputs = self.model(student_ids, item_ids, knowledge_ids)
                else:
                    outputs = self.model(features)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                        
                predictions = (outputs > 0.5).float()
                
            accuracy = (predictions.squeeze() == labels).float().mean().item()
            
            return {
                "accuracy": accuracy,
                "client_id": self.client_id,
                "sample_count": len(test_labels)
            }
    
    def generate_recommendations(
        self,
        student_id: int,
        available_items: List[Tuple[int, int]]
    ) -> List[Tuple[int, float]]:
        if not isinstance(self.model, RecommendationModel):
            raise ValueError("Model is not a RecommendationModel")
            
        item_ids = [item[0] for item in available_items]
        knowledge_ids = [item[1] for item in available_items]
        
        scores = self.model.predict_score(
            student_id=student_id,
            item_ids=item_ids,
            knowledge_ids=knowledge_ids
        )
        
        recommendations = sorted(
            zip(item_ids, scores),
            key=lambda x: x[1],
            reverse=True
        )
        
        return recommendations
    
    def predict_learning_state(
        self,
        history_sequence: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not isinstance(self.model, LearningStateModel):
            raise ValueError("Model is not a LearningStateModel")
            
        self.model.eval()
        with torch.no_grad():
            sequence = torch.tensor(history_sequence, dtype=torch.float32).unsqueeze(0)
            mastery, difficulty = self.model(sequence)
            
            return mastery.squeeze().numpy(), difficulty.squeeze().numpy()
