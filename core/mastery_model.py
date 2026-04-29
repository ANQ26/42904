import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import math


@dataclass
class ForgettingCurve:
    initial_strength: float = 0.5
    decay_rate: float = 0.01
    half_life_hours: float = 72.0
    
    def calculate_retention(
        self,
        hours_since_last: float,
        current_strength: float = None
    ) -> float:
        if hours_since_last <= 0:
            return current_strength if current_strength is not None else self.initial_strength
            
        if current_strength is None:
            current_strength = self.initial_strength
            
        if current_strength <= 0:
            return 0.0
            
        decay_factor = np.exp(-self.decay_rate * hours_since_last)
        
        retained = current_strength * decay_factor
        
        return max(0.0, retained)
        
    def calculate_half_life(self, strength: float) -> float:
        if strength <= 0:
            return 0.0
        if self.decay_rate <= 0:
            return float('inf')
        return np.log(2) / self.decay_rate
        
    def update_decay_rate_from_half_life(self, half_life_hours: float):
        if half_life_hours <= 0:
            self.decay_rate = 0.0
        else:
            self.decay_rate = np.log(2) / half_life_hours


@dataclass
class LearningRateScheduler:
    base_rate: float = 0.1
    min_rate: float = 0.01
    max_rate: float = 0.5
    
    def calculate_learning_rate(
        self,
        current_mastery: float,
        recent_accuracy: float,
        consecutive_correct: int,
        consecutive_incorrect: int,
        total_attempts: int
    ) -> float:
        difficulty_factor = 1.0 - current_mastery
        
        if recent_accuracy >= 0.9:
            accuracy_factor = 0.3
        elif recent_accuracy >= 0.7:
            accuracy_factor = 0.6
        elif recent_accuracy >= 0.5:
            accuracy_factor = 1.0
        else:
            accuracy_factor = 1.5
            
        streak_factor = 1.0
        if consecutive_correct >= 3:
            streak_factor = 0.7
        elif consecutive_incorrect >= 2:
            streak_factor = 1.3
            
        experience_factor = 1.0
        if total_attempts < 5:
            experience_factor = 1.2
        elif total_attempts > 20:
            experience_factor = 0.8
            
        learning_rate = self.base_rate * difficulty_factor * accuracy_factor * streak_factor * experience_factor
        
        learning_rate = max(self.min_rate, min(self.max_rate, learning_rate))
        
        return learning_rate


@dataclass
class AdvancedKnowledgePointState:
    kp_id: int
    mastery_level: float = 0.0
    effective_mastery: float = 0.0
    difficulty: float = 0.5
    attempts: int = 0
    correct_attempts: int = 0
    last_attempt_time: float = 0.0
    first_attempt_time: float = 0.0
    
    base_learning_rate: float = 0.1
    current_learning_rate: float = 0.1
    forgetting_rate: float = 0.01
    half_life_hours: float = 72.0
    
    consecutive_correct: int = 0
    consecutive_incorrect: int = 0
    longest_streak: int = 0
    
    recent_attempts: deque = field(default_factory=lambda: deque(maxlen=10))
    response_times: deque = field(default_factory=lambda: deque(maxlen=20))
    
    mastery_history: List[Tuple[float, float]] = field(default_factory=list)
    
    def __post_init__(self):
        if len(self.recent_attempts) == 0:
            self.recent_attempts = deque(maxlen=10)
        if len(self.response_times) == 0:
            self.response_times = deque(maxlen=20)
            
    @property
    def accuracy(self) -> float:
        if self.attempts == 0:
            return 0.0
        return self.correct_attempts / self.attempts
        
    @property
    def recent_accuracy(self) -> float:
        if not self.recent_attempts:
            return 0.5
        return sum(self.recent_attempts) / len(self.recent_attempts)
        
    @property
    def avg_response_time(self) -> float:
        if not self.response_times:
            return 0.0
        return np.mean(list(self.response_times))
        
    def update(
        self,
        correct: bool,
        timestamp: float,
        response_time_seconds: float = None,
        item_difficulty: float = None
    ) -> Dict[str, Any]:
        if self.attempts == 0:
            self.first_attempt_time = timestamp
            
        self.attempts += 1
        if correct:
            self.correct_attempts += 1
            
        if item_difficulty is not None:
            self.difficulty = item_difficulty
            
        if self.last_attempt_time > 0 and timestamp > self.last_attempt_time:
            hours_since_last = (timestamp - self.last_attempt_time) / 3600.0
            
            forgetting_curve = ForgettingCurve(
                initial_strength=self.mastery_level,
                decay_rate=self.forgetting_rate,
                half_life_hours=self.half_life_hours
            )
            
            self.effective_mastery = forgetting_curve.calculate_retention(
                hours_since_last=hours_since_last,
                current_strength=self.mastery_level
            )
        else:
            self.effective_mastery = self.mastery_level
            
        if correct:
            self.consecutive_correct += 1
            self.consecutive_incorrect = 0
            if self.consecutive_correct > self.longest_streak:
                self.longest_streak = self.consecutive_correct
        else:
            self.consecutive_incorrect += 1
            self.consecutive_correct = 0
            
        self.recent_attempts.append(1 if correct else 0)
        
        if response_time_seconds is not None:
            self.response_times.append(response_time_seconds)
            
        lr_scheduler = LearningRateScheduler(
            base_rate=self.base_learning_rate
        )
        
        self.current_learning_rate = lr_scheduler.calculate_learning_rate(
            current_mastery=self.effective_mastery,
            recent_accuracy=self.recent_accuracy,
            consecutive_correct=self.consecutive_correct,
            consecutive_incorrect=self.consecutive_incorrect,
            total_attempts=self.attempts
        )
        
        if correct:
            if self.attempts >= 5:
                half_life_adjustment = 1.2 if self.recent_accuracy >= 0.7 else 0.9
            else:
                half_life_adjustment = 1.0
                
            self.half_life_hours = min(168.0, max(24.0, self.half_life_hours * half_life_adjustment))
            self.forgetting_rate = np.log(2) / self.half_life_hours
            
            potential_gain = 1.0 - self.effective_mastery
            mastery_increment = self.current_learning_rate * potential_gain
            
            difficulty_factor = 1.0 - self.difficulty
            mastery_increment *= (0.5 + 0.5 * difficulty_factor)
            
            streak_bonus = min(0.1, self.consecutive_correct * 0.02)
            mastery_increment *= (1.0 + streak_bonus)
            
            self.mastery_level = min(1.0, self.effective_mastery + mastery_increment)
            
        else:
            mastery_decrement = 0.05 * self.effective_mastery
            
            if self.consecutive_incorrect >= 2:
                mastery_decrement *= 1.5
                
            self.mastery_level = max(0.0, self.effective_mastery - mastery_decrement)
            
        self.mastery_history.append((timestamp, self.mastery_level))
        if len(self.mastery_history) > 100:
            self.mastery_history = self.mastery_history[-100:]
            
        self.last_attempt_time = timestamp
        self.effective_mastery = self.mastery_level
        
        return {
            'kp_id': self.kp_id,
            'previous_mastery': self.effective_mastery - (mastery_increment if correct else -mastery_decrement) if 'mastery_increment' in dir() else self.mastery_level,
            'new_mastery': self.mastery_level,
            'learning_rate_used': self.current_learning_rate,
            'half_life_hours': self.half_life_hours,
            'consecutive_streak': self.consecutive_correct if correct else -self.consecutive_incorrect
        }
        
    def predict_performance(self, item_difficulty: float = 0.5) -> float:
        if self.attempts == 0:
            return 0.5
            
        effective_mastery = self.effective_mastery
        
        performance = effective_mastery / (effective_mastery + item_difficulty * (1 - effective_mastery) + 1e-6)
        
        confidence_factor = 1.0
        if self.attempts < 3:
            confidence_factor = 0.7
        elif self.attempts < 10:
            confidence_factor = 0.85
            
        performance = performance * confidence_factor + 0.5 * (1 - confidence_factor)
        
        return np.clip(performance, 0.0, 1.0)
        
    def predict_forgetting(self, hours_in_future: float) -> float:
        if self.attempts == 0:
            return 0.0
            
        forgetting_curve = ForgettingCurve(
            decay_rate=self.forgetting_rate,
            half_life_hours=self.half_life_hours
        )
        
        predicted_mastery = forgetting_curve.calculate_retention(
            hours_since_last=hours_in_future,
            current_strength=self.mastery_level
        )
        
        return predicted_mastery
        
    def get_review_urgency(self, current_time: float = None) -> float:
        if self.last_attempt_time == 0:
            return 0.0
            
        if current_time is None:
            import time
            current_time = time.time()
            
        hours_since_last = (current_time - self.last_attempt_time) / 3600.0
        
        if hours_since_last <= 0:
            return 0.0
            
        predicted_mastery = self.predict_forgetting(hours_since_last)
        
        if self.mastery_level >= 0.7:
            review_threshold = 0.5
        else:
            review_threshold = 0.3
            
        if predicted_mastery >= review_threshold:
            urgency = 0.0
        else:
            urgency = (review_threshold - predicted_mastery) / (review_threshold + 1e-6)
            
        half_life_ratio = hours_since_last / self.half_life_hours
        time_factor = min(1.0, half_life_ratio)
        
        urgency = urgency * (0.7 + 0.3 * time_factor)
        
        return min(1.0, urgency)
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'kp_id': self.kp_id,
            'mastery_level': self.mastery_level,
            'effective_mastery': self.effective_mastery,
            'difficulty': self.difficulty,
            'attempts': self.attempts,
            'correct_attempts': self.correct_attempts,
            'accuracy': self.accuracy,
            'recent_accuracy': self.recent_accuracy,
            'last_attempt_time': self.last_attempt_time,
            'first_attempt_time': self.first_attempt_time,
            'current_learning_rate': self.current_learning_rate,
            'forgetting_rate': self.forgetting_rate,
            'half_life_hours': self.half_life_hours,
            'consecutive_correct': self.consecutive_correct,
            'consecutive_incorrect': self.consecutive_incorrect,
            'longest_streak': self.longest_streak,
            'avg_response_time': self.avg_response_time
        }


class AdvancedMasteryModel:
    def __init__(
        self,
        num_knowledge_points: int,
        base_learning_rate: float = 0.1,
        base_forgetting_rate: float = 0.01
    ):
        self.num_knowledge_points = num_knowledge_points
        self.base_learning_rate = base_learning_rate
        self.base_forgetting_rate = base_forgetting_rate
        
        self.kp_states: Dict[int, AdvancedKnowledgePointState] = {}
        
        for kp_id in range(num_knowledge_points):
            self.kp_states[kp_id] = AdvancedKnowledgePointState(
                kp_id=kp_id,
                base_learning_rate=base_learning_rate,
                forgetting_rate=base_forgetting_rate
            )
            
        self.total_attempts = 0
        self.session_start_time: Dict[int, float] = {}
        
    def initialize_from_db(
        self,
        kp_id: int,
        mastery_level: float = 0.0,
        attempts: int = 0,
        correct_attempts: int = 0,
        last_attempt_time: float = 0.0,
        consecutive_correct: int = 0,
        consecutive_incorrect: int = 0,
        half_life_hours: float = 72.0
    ):
        state = AdvancedKnowledgePointState(
            kp_id=kp_id,
            mastery_level=mastery_level,
            effective_mastery=mastery_level,
            attempts=attempts,
            correct_attempts=correct_attempts,
            last_attempt_time=last_attempt_time,
            consecutive_correct=consecutive_correct,
            consecutive_incorrect=consecutive_incorrect,
            half_life_hours=half_life_hours,
            base_learning_rate=self.base_learning_rate
        )
        
        state.forgetting_rate = np.log(2) / half_life_hours
        
        self.kp_states[kp_id] = state
        
    def update_mastery(
        self,
        knowledge_point: int,
        correct: bool,
        timestamp: float = None,
        response_time_seconds: float = None,
        item_difficulty: float = 0.5
    ) -> Dict[str, Any]:
        if knowledge_point not in self.kp_states:
            self.kp_states[knowledge_point] = AdvancedKnowledgePointState(
                kp_id=knowledge_point,
                base_learning_rate=self.base_learning_rate
            )
            
        state = self.kp_states[knowledge_point]
        
        if timestamp is None:
            import time
            timestamp = time.time()
            
        result = state.update(
            correct=correct,
            timestamp=timestamp,
            response_time_seconds=response_time_seconds,
            item_difficulty=item_difficulty
        )
        
        self.total_attempts += 1
        
        return result
        
    def get_mastery_vector(self) -> np.ndarray:
        mastery = np.zeros(self.num_knowledge_points, dtype=np.float32)
        
        for kp_id, state in self.kp_states.items():
            if kp_id < self.num_knowledge_points:
                mastery[kp_id] = state.effective_mastery
                
        return mastery
        
    def get_effective_mastery(self, knowledge_point: int, current_time: float = None) -> float:
        if knowledge_point not in self.kp_states:
            return 0.0
            
        state = self.kp_states[knowledge_point]
        
        if state.last_attempt_time == 0:
            return state.mastery_level
            
        if current_time is None:
            import time
            current_time = time.time()
            
        hours_since_last = (current_time - state.last_attempt_time) / 3600.0
        
        if hours_since_last <= 0:
            return state.mastery_level
            
        forgetting_curve = ForgettingCurve(
            decay_rate=state.forgetting_rate,
            half_life_hours=state.half_life_hours
        )
        
        return forgetting_curve.calculate_retention(
            hours_since_last=hours_since_last,
            current_strength=state.mastery_level
        )
        
    def get_review_recommendations(
        self,
        current_time: float = None,
        urgency_threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        if current_time is None:
            import time
            current_time = time.time()
            
        recommendations = []
        
        for kp_id, state in self.kp_states.items():
            if state.attempts == 0:
                continue
                
            urgency = state.get_review_urgency(current_time)
            
            if urgency >= urgency_threshold:
                hours_since_last = (current_time - state.last_attempt_time) / 3600.0
                
                recommendations.append({
                    'kp_id': kp_id,
                    'urgency': urgency,
                    'current_mastery': state.mastery_level,
                    'predicted_mastery': state.predict_forgetting(hours_since_last),
                    'hours_since_last': hours_since_last,
                    'half_life_hours': state.half_life_hours,
                    'attempts': state.attempts,
                    'accuracy': state.accuracy
                })
                
        recommendations.sort(key=lambda x: x['urgency'], reverse=True)
        
        return recommendations
        
    def get_learning_progress(self) -> Dict[str, Any]:
        total_attempts = sum(state.attempts for state in self.kp_states.values())
        total_correct = sum(state.correct_attempts for state in self.kp_states.values())
        
        mastered_kps = sum(1 for state in self.kp_states.values() if state.mastery_level >= 0.7 and state.attempts > 0)
        weak_kps = sum(1 for state in self.kp_states.values() if state.mastery_level < 0.3 and state.attempts > 0)
        
        weak_points = []
        strong_points = []
        
        for kp_id, state in self.kp_states.items():
            if state.attempts > 0:
                if state.mastery_level < 0.3:
                    weak_points.append({
                        'kp_id': kp_id,
                        'mastery': state.mastery_level,
                        'accuracy': state.accuracy,
                        'attempts': state.attempts,
                        'half_life_hours': state.half_life_hours
                    })
                elif state.mastery_level >= 0.7:
                    strong_points.append({
                        'kp_id': kp_id,
                        'mastery': state.mastery_level,
                        'accuracy': state.accuracy,
                        'attempts': state.attempts,
                        'half_life_hours': state.half_life_hours
                    })
                    
        weak_points.sort(key=lambda x: x['mastery'])
        strong_points.sort(key=lambda x: x['mastery'], reverse=True)
        
        return {
            'total_interactions': total_attempts,
            'total_correct': total_correct,
            'overall_accuracy': total_correct / total_attempts if total_attempts > 0 else 0.0,
            'mastered_knowledge_points': mastered_kps,
            'weak_knowledge_points': weak_kps,
            'weak_points_detail': weak_points[:5],
            'strong_points_detail': strong_points[:5],
            'mastery_distribution': {
                kp_id: state.to_dict()
                for kp_id, state in self.kp_states.items()
                if state.attempts > 0
            }
        }
