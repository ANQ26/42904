import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
from collections import defaultdict


@dataclass
class TemporalConfig:
    input_dim: int = 10
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    max_sequence_length: int = 100


class SequenceEncoder(nn.Module):
    def __init__(self, config: TemporalConfig = None):
        super().__init__()
        self.config = config or TemporalConfig()
        
        self.input_projection = nn.Linear(
            self.config.input_dim,
            self.config.hidden_dim
        )
        
        self.positional_encoding = PositionalEncoding(
            self.config.hidden_dim,
            self.config.dropout,
            self.config.max_sequence_length
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.hidden_dim,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.hidden_dim * 2,
            dropout=self.config.dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.num_layers
        )
        
        self.lstm = nn.LSTM(
            input_size=self.config.hidden_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0
        )
        
        self.fusion_layer = nn.Linear(
            self.config.hidden_dim * 3,
            self.config.hidden_dim
        )
        
    def forward(
        self,
        sequence: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = sequence.size()
        
        x = self.input_projection(sequence)
        
        x_pos = self.positional_encoding(x)
        
        if mask is not None:
            key_padding_mask = (mask == 0)
        else:
            key_padding_mask = None
            
        transformer_out = self.transformer_encoder(
            x_pos,
            src_key_padding_mask=key_padding_mask
        )
        
        lstm_out, (h_n, _) = self.lstm(x)
        
        lstm_last = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        
        transformer_last = transformer_out[:, -1, :]
        
        fused = torch.cat([transformer_last, lstm_last], dim=-1)
        fused = self.fusion_layer(fused)
        
        return fused, transformer_out
    
    def encode_sequence(
        self,
        sequence: np.ndarray
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)
            encoded, _ = self.forward(tensor)
            return encoded.squeeze().numpy()


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 5000
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)
        
        q = self.query_proj(query).view(batch_size, -1, self.num_heads, self.hidden_dim // self.num_heads)
        k = self.key_proj(key).view(batch_size, -1, self.num_heads, self.hidden_dim // self.num_heads)
        v = self.value_proj(value).view(batch_size, -1, self.num_heads, self.hidden_dim // self.num_heads)
        
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.hidden_dim // self.num_heads)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, -1e9)
            
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        output = torch.matmul(attn_weights, v)
        
        output = output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.hidden_dim
        )
        
        output = self.output_proj(output)
        
        return output, attn_weights


class LearningStateTracker(nn.Module):
    def __init__(
        self,
        num_knowledge_points: int,
        hidden_dim: int = 128,
        num_layers: int = 2
    ):
        super().__init__()
        self.num_knowledge_points = num_knowledge_points
        self.hidden_dim = hidden_dim
        
        self.gru = nn.GRU(
            input_size=num_knowledge_points * 2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        self.state_proj = nn.Linear(hidden_dim, num_knowledge_points * 2)
        
        self.attention = TemporalAttention(hidden_dim)
        
        self.mastery_gate = nn.Sequential(
            nn.Linear(hidden_dim + num_knowledge_points, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_knowledge_points),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        interaction_sequence: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = interaction_sequence.size()
        
        gru_out, final_hidden = self.gru(interaction_sequence, initial_state)
        
        query = final_hidden[-1].unsqueeze(1)
        
        attended, attn_weights = self.attention(query, gru_out, gru_out)
        
        state_params = self.state_proj(attended.squeeze(1))
        
        mastery = torch.sigmoid(state_params[:, :self.num_knowledge_points])
        learning_rate = F.softplus(state_params[:, self.num_knowledge_points:])
        
        gate_input = torch.cat([attended.squeeze(1), mastery], dim=-1)
        refined_mastery = self.mastery_gate(gate_input)
        
        return refined_mastery, learning_rate, attn_weights
    
    def update_state(
        self,
        current_state: np.ndarray,
        new_interaction: Tuple[int, bool]
    ) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            kp, correct = new_interaction
            
            interaction_vector = np.zeros(self.num_knowledge_points * 2)
            if correct:
                interaction_vector[kp] = 1.0
            else:
                interaction_vector[kp + self.num_knowledge_points] = 1.0
                
            sequence = torch.tensor(
                [interaction_vector],
                dtype=torch.float32
            ).unsqueeze(0)
            
            if current_state is not None:
                initial_hidden = torch.tensor(
                    current_state,
                    dtype=torch.float32
                ).unsqueeze(0).unsqueeze(0)
            else:
                initial_hidden = None
                
            mastery, learning_rate, _ = self.forward(sequence, initial_hidden)
            
            return mastery.squeeze().numpy()
    
    def predict_next_performance(
        self,
        history: List[Tuple[int, bool]],
        target_kp: int
    ) -> float:
        self.eval()
        with torch.no_grad():
            sequence = []
            for kp, correct in history:
                vec = np.zeros(self.num_knowledge_points * 2)
                if correct:
                    vec[kp] = 1.0
                else:
                    vec[kp + self.num_knowledge_points] = 1.0
                sequence.append(vec)
                
            sequence = torch.tensor([sequence], dtype=torch.float32)
            
            mastery, _, _ = self.forward(sequence)
            
            return mastery[0, target_kp].item()


class TimeAwareLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size + 1,
            hidden_size,
            num_layers,
            batch_first=True
        )
        
        self.time_gate = nn.Sequential(
            nn.Linear(hidden_size + 1, hidden_size),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        sequence: torch.Tensor,
        time_intervals: torch.Tensor,
        initial_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        combined = torch.cat([sequence, time_intervals.unsqueeze(-1)], dim=-1)
        
        lstm_out, (h_n, c_n) = self.lstm(combined, initial_state)
        
        batch_size, seq_len, _ = lstm_out.size()
        
        time_gate_input = torch.cat([
            lstm_out,
            time_intervals.unsqueeze(-1).expand(-1, seq_len, -1)
        ], dim=-1)
        
        time_weights = self.time_gate(time_gate_input)
        
        weighted_out = lstm_out * time_weights
        
        return weighted_out, (h_n, c_n)
