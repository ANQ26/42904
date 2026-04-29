import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


class RecommendationModel(nn.Module):
    def __init__(
        self,
        num_students: int,
        num_items: int,
        num_knowledge_points: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128
    ):
        super().__init__()
        self.num_students = num_students
        self.num_items = num_items
        self.num_knowledge_points = num_knowledge_points
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        self.student_embedding = nn.Embedding(num_students, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.knowledge_embedding = nn.Embedding(num_knowledge_points, embedding_dim)
        
        self.fc1 = nn.Linear(embedding_dim * 3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(
        self,
        student_ids: torch.Tensor,
        item_ids: torch.Tensor,
        knowledge_ids: torch.Tensor
    ) -> torch.Tensor:
        student_emb = self.student_embedding(student_ids)
        item_emb = self.item_embedding(item_ids)
        knowledge_emb = self.knowledge_embedding(knowledge_ids)
        
        concat = torch.cat([student_emb, item_emb, knowledge_emb], dim=-1)
        
        x = F.relu(self.fc1(concat))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)
        
        return torch.sigmoid(logits)
    
    def predict_score(
        self,
        student_id: int,
        item_ids: List[int],
        knowledge_ids: List[int]
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            student_tensor = torch.tensor([student_id] * len(item_ids), dtype=torch.long)
            item_tensor = torch.tensor(item_ids, dtype=torch.long)
            knowledge_tensor = torch.tensor(knowledge_ids, dtype=torch.long)
            
            scores = self.forward(student_tensor, item_tensor, knowledge_tensor)
            return scores.squeeze().numpy()


class LearningStateModel(nn.Module):
    def __init__(
        self,
        num_knowledge_points: int,
        input_dim: int = 10,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_knowledge_points = num_knowledge_points
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_state = nn.Linear(hidden_dim, num_knowledge_points * 2)
        self.fc_prediction = nn.Linear(hidden_dim + num_knowledge_points, num_knowledge_points)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        sequence: torch.Tensor,
        knowledge_target: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = sequence.size()
        
        lstm_out, (h_n, c_n) = self.lstm(sequence)
        
        last_hidden = h_n[-1]
        
        state_params = self.fc_state(last_hidden)
        mastery_level = torch.sigmoid(state_params[:, :self.num_knowledge_points])
        difficulty = F.softplus(state_params[:, self.num_knowledge_points:])
        
        if knowledge_target is not None:
            concat = torch.cat([last_hidden, knowledge_target], dim=-1)
            prediction = torch.sigmoid(self.fc_prediction(concat))
            return mastery_level, difficulty, prediction
        
        return mastery_level, difficulty
    
    def predict_next_performance(
        self,
        sequence: torch.Tensor,
        knowledge_point: int
    ) -> float:
        self.eval()
        with torch.no_grad():
            batch_size = 1
            knowledge_onehot = torch.zeros(batch_size, self.num_knowledge_points)
            knowledge_onehot[:, knowledge_point] = 1.0
            
            mastery, difficulty, prediction = self.forward(
                sequence.unsqueeze(0),
                knowledge_onehot
            )
            
            return prediction[0, knowledge_point].item()


class KnowledgeTracingModel(nn.Module):
    def __init__(
        self,
        num_knowledge_points: int,
        hidden_dim: int = 100
    ):
        super().__init__()
        self.num_knowledge_points = num_knowledge_points
        self.hidden_dim = hidden_dim
        
        self.embedding = nn.Embedding(num_knowledge_points * 2, hidden_dim)
        
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim, num_knowledge_points)
        
    def forward(
        self,
        interaction_sequence: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len = interaction_sequence.size()
        
        embedded = self.embedding(interaction_sequence)
        
        lstm_out, _ = self.lstm(embedded)
        
        logits = self.fc(lstm_out)
        
        return torch.sigmoid(logits)
    
    def predict_mastery(
        self,
        history: List[Tuple[int, bool]]
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            sequence = []
            for kp, correct in history:
                idx = kp * 2 + (1 if correct else 0)
                sequence.append(idx)
            
            tensor = torch.tensor([sequence], dtype=torch.long)
            predictions = self.forward(tensor)
            
            return predictions[0, -1].numpy()
