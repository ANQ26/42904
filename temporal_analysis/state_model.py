import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
from copy import deepcopy


@dataclass
class KnowledgePointState:
    kp_id: int
    mastery_level: float = 0.0
    difficulty: float = 0.5
    attempts: int = 0
    correct_attempts: int = 0
    last_attempt_time: float = 0.0
    learning_rate: float = 0.0
    forgetting_rate: float = 0.01
    
    @property
    def accuracy(self) -> float:
        if self.attempts == 0:
            return 0.0
        return self.correct_attempts / self.attempts
    
    def update(
        self,
        correct: bool,
        timestamp: float,
        learning_rate: Optional[float] = None
    ):
        self.attempts += 1
        if correct:
            self.correct_attempts += 1
            
        if learning_rate is not None:
            self.learning_rate = learning_rate
            
        time_since_last = timestamp - self.last_attempt_time
        if self.last_attempt_time > 0 and time_since_last > 0:
            hours_since_last = time_since_last / 3600.0
            forgetting_factor = np.exp(-self.forgetting_rate * hours_since_last)
            self.mastery_level = self.mastery_level * forgetting_factor
            
        if correct:
            increment = self.learning_rate * (1 - self.mastery_level)
            self.mastery_level = min(1.0, self.mastery_level + increment)
        else:
            decrement = 0.1 * self.mastery_level
            self.mastery_level = max(0.0, self.mastery_level - decrement)
            
        self.last_attempt_time = timestamp


class DynamicLearningState:
    def __init__(
        self,
        student_id: int,
        num_knowledge_points: int,
        initial_mastery: Optional[np.ndarray] = None
    ):
        self.student_id = student_id
        self.num_knowledge_points = num_knowledge_points
        
        self.kp_states: Dict[int, KnowledgePointState] = {}
        
        if initial_mastery is None:
            initial_mastery = np.zeros(num_knowledge_points)
            
        for kp_id in range(num_knowledge_points):
            self.kp_states[kp_id] = KnowledgePointState(
                kp_id=kp_id,
                mastery_level=initial_mastery[kp_id]
            )
            
        self.interaction_history = []
        self.weak_knowledge_points = []
        self.strong_knowledge_points = []
        
    def update_state(
        self,
        knowledge_point: int,
        correct: bool,
        timestamp: float,
        item_difficulty: float = 0.5
    ):
        if knowledge_point not in self.kp_states:
            self.kp_states[knowledge_point] = KnowledgePointState(
                kp_id=knowledge_point
            )
            
        kp_state = self.kp_states[knowledge_point]
        kp_state.difficulty = item_difficulty
        
        recent_accuracy = self._calculate_recent_accuracy(knowledge_point, window=5)
        learning_rate = 0.1 + 0.2 * (1 - recent_accuracy)
        
        kp_state.update(correct, timestamp, learning_rate)
        
        self.interaction_history.append({
            'knowledge_point': knowledge_point,
            'correct': correct,
            'timestamp': timestamp,
            'difficulty': item_difficulty
        })
        
        self._update_weak_strong_points()
        
    def _calculate_recent_accuracy(
        self,
        knowledge_point: int,
        window: int = 5
    ) -> float:
        kp_history = [
            h for h in self.interaction_history
            if h['knowledge_point'] == knowledge_point
        ][-window:]
        
        if not kp_history:
            return 0.5
            
        return sum(1 for h in kp_history if h['correct']) / len(kp_history)
    
    def _update_weak_strong_points(
        self,
        weak_threshold: float = 0.3,
        strong_threshold: float = 0.7
    ):
        self.weak_knowledge_points = []
        self.strong_knowledge_points = []
        
        for kp_id, state in self.kp_states.items():
            if state.attempts > 0:
                if state.mastery_level < weak_threshold:
                    self.weak_knowledge_points.append({
                        'kp_id': kp_id,
                        'mastery': state.mastery_level,
                        'accuracy': state.accuracy,
                        'attempts': state.attempts
                    })
                elif state.mastery_level > strong_threshold:
                    self.strong_knowledge_points.append({
                        'kp_id': kp_id,
                        'mastery': state.mastery_level,
                        'accuracy': state.accuracy,
                        'attempts': state.attempts
                    })
                    
        self.weak_knowledge_points.sort(key=lambda x: x['mastery'])
        self.strong_knowledge_points.sort(key=lambda x: x['mastery'], reverse=True)
        
    def get_mastery_vector(self) -> np.ndarray:
        mastery = np.zeros(self.num_knowledge_points)
        for kp_id, state in self.kp_states.items():
            if kp_id < self.num_knowledge_points:
                mastery[kp_id] = state.mastery_level
        return mastery
    
    def get_difficulty_vector(self) -> np.ndarray:
        difficulty = np.ones(self.num_knowledge_points) * 0.5
        for kp_id, state in self.kp_states.items():
            if kp_id < self.num_knowledge_points:
                difficulty[kp_id] = state.difficulty
        return difficulty
    
    def predict_performance(
        self,
        knowledge_point: int
    ) -> float:
        if knowledge_point not in self.kp_states:
            return 0.5
            
        state = self.kp_states[knowledge_point]
        
        mastery = state.mastery_level
        difficulty = state.difficulty
        
        performance = mastery / (mastery + difficulty * (1 - mastery) + 1e-6)
        
        return np.clip(performance, 0.0, 1.0)
    
    def get_learning_progress(self) -> Dict:
        total_attempts = sum(state.attempts for state in self.kp_states.values())
        total_correct = sum(state.correct_attempts for state in self.kp_states.values())
        
        mastered_kps = sum(1 for state in self.kp_states.values() if state.mastery_level >= 0.7)
        weak_kps = len(self.weak_knowledge_points)
        
        return {
            'student_id': self.student_id,
            'total_interactions': total_attempts,
            'total_correct': total_correct,
            'overall_accuracy': total_correct / total_attempts if total_attempts > 0 else 0.0,
            'mastered_knowledge_points': mastered_kps,
            'weak_knowledge_points': weak_kps,
            'weak_points_detail': self.weak_knowledge_points[:5],
            'strong_points_detail': self.strong_knowledge_points[:5],
            'mastery_distribution': {
                kp_id: state.mastery_level
                for kp_id, state in self.kp_states.items()
            }
        }


class KnowledgeStateTransition:
    def __init__(self, num_knowledge_points: int):
        self.num_knowledge_points = num_knowledge_points
        
        self.transition_counts = defaultdict(lambda: defaultdict(int))
        self.transition_probabilities = None
        
        self.prerequisite_graph = self._build_default_prerequisites()
        
    def _build_default_prerequisites(self) -> Dict[int, List[int]]:
        prerequisites = {}
        for i in range(self.num_knowledge_points):
            if i > 0:
                prerequisites[i] = [i - 1]
            else:
                prerequisites[i] = []
        return prerequisites
    
    def update_transition(
        self,
        from_kp: int,
        to_kp: int,
        success: bool
    ):
        key = (from_kp, to_kp, int(success))
        self.transition_counts[from_kp][(to_kp, success)] += 1
        
    def build_transition_matrix(self):
        matrix = np.zeros((self.num_knowledge_points, self.num_knowledge_points))
        
        for from_kp in range(self.num_knowledge_points):
            total = sum(count for (to_kp, success), count in self.transition_counts[from_kp].items())
            
            if total > 0:
                for (to_kp, success), count in self.transition_counts[from_kp].items():
                    if success:
                        matrix[from_kp, to_kp] += count / total
                        
        self.transition_probabilities = matrix
        return matrix
    
    def get_recommended_next(
        self,
        current_kp: int,
        mastery_levels: np.ndarray,
        top_n: int = 3
    ) -> List[Dict]:
        if self.transition_probabilities is None:
            self.build_transition_matrix()
            
        candidates = []
        
        for next_kp in range(self.num_knowledge_points):
            if next_kp == current_kp:
                continue
                
            prereqs = self.prerequisite_graph.get(next_kp, [])
            prereqs_met = all(mastery_levels[p] >= 0.5 for p in prereqs)
            
            if not prereqs_met:
                continue
                
            transition_prob = self.transition_probabilities[current_kp, next_kp]
            
            mastery_gap = 1.0 - mastery_levels[next_kp]
            
            score = transition_prob * 0.6 + mastery_gap * 0.4
            
            candidates.append({
                'kp_id': next_kp,
                'transition_probability': transition_prob,
                'mastery_gap': mastery_gap,
                'score': score
            })
            
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return candidates[:top_n]
    
    def add_prerequisite(self, kp: int, prerequisite: int):
        if kp not in self.prerequisite_graph:
            self.prerequisite_graph[kp] = []
        if prerequisite not in self.prerequisite_graph[kp]:
            self.prerequisite_graph[kp].append(prerequisite)
