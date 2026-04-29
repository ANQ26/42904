import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
from scipy.stats import entropy


@dataclass
class TemporalFeatures:
    session_features: Dict
    activity_features: Dict
    performance_features: Dict
    transition_features: Dict
    engagement_features: Dict


class TemporalFeatureExtractor:
    def __init__(
        self,
        num_knowledge_points: int,
        session_threshold_minutes: float = 30.0
    ):
        self.num_knowledge_points = num_knowledge_points
        self.session_threshold = session_threshold_minutes * 60
        
    def extract_all_features(
        self,
        interactions: List[Dict]
    ) -> TemporalFeatures:
        if not interactions:
            return TemporalFeatures(
                session_features={},
                activity_features={},
                performance_features={},
                transition_features={},
                engagement_features={}
            )
            
        sorted_interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        sessions = self._split_into_sessions(sorted_interactions)
        
        session_features = self._extract_session_features(sessions)
        activity_features = self._extract_activity_features(sorted_interactions, sessions)
        performance_features = self._extract_performance_features(sorted_interactions)
        transition_features = self._extract_transition_features(sorted_interactions)
        engagement_features = self._extract_engagement_features(sorted_interactions, sessions)
        
        return TemporalFeatures(
            session_features=session_features,
            activity_features=activity_features,
            performance_features=performance_features,
            transition_features=transition_features,
            engagement_features=engagement_features
        )
    
    def _split_into_sessions(
        self,
        interactions: List[Dict]
    ) -> List[List[Dict]]:
        if not interactions:
            return []
            
        sessions = []
        current_session = [interactions[0]]
        
        for interaction in interactions[1:]:
            prev_time = current_session[-1].get('timestamp', 0)
            current_time = interaction.get('timestamp', 0)
            
            time_diff = current_time - prev_time
            
            if time_diff > self.session_threshold:
                sessions.append(current_session)
                current_session = [interaction]
            else:
                current_session.append(interaction)
                
        if current_session:
            sessions.append(current_session)
            
        return sessions
    
    def _extract_session_features(
        self,
        sessions: List[List[Dict]]
    ) -> Dict:
        if not sessions:
            return {}
            
        session_lengths = [len(s) for s in sessions]
        session_durations = []
        
        for session in sessions:
            if len(session) >= 2:
                start_time = session[0].get('timestamp', 0)
                end_time = session[-1].get('timestamp', 0)
                duration_minutes = (end_time - start_time) / 60.0
                session_durations.append(duration_minutes)
                
        return {
            'num_sessions': len(sessions),
            'avg_session_length': np.mean(session_lengths),
            'std_session_length': np.std(session_lengths),
            'max_session_length': np.max(session_lengths) if session_lengths else 0,
            'min_session_length': np.min(session_lengths) if session_lengths else 0,
            'avg_session_duration_minutes': np.mean(session_durations) if session_durations else 0,
            'std_session_duration_minutes': np.std(session_durations) if session_durations else 0
        }
    
    def _extract_activity_features(
        self,
        interactions: List[Dict],
        sessions: List[List[Dict]]
    ) -> Dict:
        if not interactions:
            return {}
            
        timestamps = [h.get('timestamp', 0) for h in interactions]
        
        if len(timestamps) >= 2:
            time_intervals = np.diff(timestamps) / 60.0
        else:
            time_intervals = np.array([0])
            
        kp_distribution = defaultdict(int)
        action_distribution = defaultdict(int)
        
        for interaction in interactions:
            kp = interaction.get('knowledge_point', 0)
            action = interaction.get('action_type', 'practice')
            kp_distribution[kp] += 1
            action_distribution[action] += 1
            
        kp_counts = list(kp_distribution.values())
        action_counts = list(action_distribution.values())
        
        kp_entropy = entropy(kp_counts) if kp_counts else 0
        action_entropy = entropy(action_counts) if action_counts else 0
        
        unique_kps = len(kp_distribution)
        unique_actions = len(action_distribution)
        
        time_of_day = []
        for ts in timestamps:
            hour = (ts % 86400) / 3600
            time_of_day.append(hour)
            
        morning_count = sum(1 for h in time_of_day if 6 <= h < 12)
        afternoon_count = sum(1 for h in time_of_day if 12 <= h < 18)
        evening_count = sum(1 for h in time_of_day if 18 <= h < 24)
        night_count = sum(1 for h in time_of_day if 0 <= h < 6)
        
        return {
            'total_interactions': len(interactions),
            'avg_time_interval_minutes': np.mean(time_intervals),
            'std_time_interval_minutes': np.std(time_intervals),
            'unique_knowledge_points': unique_kps,
            'unique_actions': unique_actions,
            'kp_diversity_entropy': kp_entropy,
            'action_diversity_entropy': action_entropy,
            'kp_distribution': dict(kp_distribution),
            'action_distribution': dict(action_distribution),
            'time_distribution': {
                'morning': morning_count,
                'afternoon': afternoon_count,
                'evening': evening_count,
                'night': night_count
            }
        }
    
    def _extract_performance_features(
        self,
        interactions: List[Dict]
    ) -> Dict:
        if not interactions:
            return {}
            
        correct_sequence = [1 if h.get('correct', False) else 0 for h in interactions]
        
        overall_accuracy = np.mean(correct_sequence)
        
        kp_performance = defaultdict(lambda: {'correct': 0, 'total': 0})
        for interaction in interactions:
            kp = interaction.get('knowledge_point', 0)
            correct = interaction.get('correct', False)
            kp_performance[kp]['total'] += 1
            if correct:
                kp_performance[kp]['correct'] += 1
                
        kp_accuracies = [
            stats['correct'] / stats['total']
            for stats in kp_performance.values()
            if stats['total'] > 0
        ]
        
        streaks = []
        current_streak = 0
        for correct in correct_sequence:
            if correct == 1:
                current_streak += 1
            else:
                if current_streak > 0:
                    streaks.append(current_streak)
                current_streak = 0
        if current_streak > 0:
            streaks.append(current_streak)
            
        window = 5
        if len(correct_sequence) >= window:
            recent_accuracy = np.mean(correct_sequence[-window:])
            if len(correct_sequence) >= window * 2:
                previous_accuracy = np.mean(correct_sequence[-window*2:-window])
                improvement = recent_accuracy - previous_accuracy
            else:
                improvement = 0.0
        else:
            recent_accuracy = overall_accuracy
            improvement = 0.0
            
        return {
            'overall_accuracy': overall_accuracy,
            'avg_kp_accuracy': np.mean(kp_accuracies) if kp_accuracies else 0.0,
            'std_kp_accuracy': np.std(kp_accuracies) if kp_accuracies else 0.0,
            'max_correct_streak': max(streaks) if streaks else 0,
            'avg_correct_streak': np.mean(streaks) if streaks else 0,
            'recent_accuracy': recent_accuracy,
            'improvement_trend': improvement,
            'kp_performance': {
                kp: {
                    'accuracy': stats['correct'] / stats['total'],
                    'attempts': stats['total']
                }
                for kp, stats in kp_performance.items()
            }
        }
    
    def _extract_transition_features(
        self,
        interactions: List[Dict]
    ) -> Dict:
        if len(interactions) < 2:
            return {}
            
        transitions = defaultdict(int)
        same_kp_transitions = 0
        different_kp_transitions = 0
        
        for i in range(len(interactions) - 1):
            from_kp = interactions[i].get('knowledge_point', 0)
            to_kp = interactions[i + 1].get('knowledge_point', 0)
            
            transitions[(from_kp, to_kp)] += 1
            
            if from_kp == to_kp:
                same_kp_transitions += 1
            else:
                different_kp_transitions += 1
                
        total_transitions = len(interactions) - 1
        persistence_ratio = same_kp_transitions / total_transitions if total_transitions > 0 else 0
        
        transition_matrix = np.zeros((self.num_knowledge_points, self.num_knowledge_points))
        for (from_kp, to_kp), count in transitions.items():
            if from_kp < self.num_knowledge_points and to_kp < self.num_knowledge_points:
                transition_matrix[from_kp, to_kp] = count
                
        row_sums = transition_matrix.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(
            transition_matrix,
            row_sums,
            out=np.zeros_like(transition_matrix),
            where=row_sums != 0
        )
        
        return {
            'total_transitions': total_transitions,
            'persistence_ratio': persistence_ratio,
            'exploration_ratio': 1 - persistence_ratio,
            'num_unique_transitions': len(transitions),
            'transition_matrix': transition_matrix.tolist()
        }
    
    def _extract_engagement_features(
        self,
        interactions: List[Dict],
        sessions: List[List[Dict]]
    ) -> Dict:
        if not interactions:
            return {}
            
        total_time = 0
        if len(interactions) >= 2:
            start_time = interactions[0].get('timestamp', 0)
            end_time = interactions[-1].get('timestamp', 0)
            total_time = (end_time - start_time) / 3600.0
            
        interaction_density = len(interactions) / total_time if total_time > 0 else 0
        
        if sessions:
            avg_session_frequency = len(sessions) / max(total_time, 0.1)
        else:
            avg_session_frequency = 0
            
        correct = [1 if h.get('correct', False) else 0 for h in interactions]
        
        if len(correct) >= 2:
            autocorr = np.corrcoef(correct[:-1], correct[1:])[0, 1]
            if np.isnan(autocorr):
                autocorr = 0.0
        else:
            autocorr = 0.0
            
        kp_sequence = [h.get('knowledge_point', 0) for h in interactions]
        
        if len(kp_sequence) >= 2:
            repetitions = sum(1 for i in range(len(kp_sequence) - 1) 
                             if kp_sequence[i] == kp_sequence[i + 1])
            repetition_ratio = repetitions / (len(kp_sequence) - 1)
        else:
            repetition_ratio = 0.0
            
        return {
            'total_study_hours': total_time,
            'interaction_density_per_hour': interaction_density,
            'session_frequency_per_hour': avg_session_frequency,
            'performance_autocorrelation': autocorr,
            'repetition_ratio': repetition_ratio,
            'engagement_score': min(1.0, (
                0.3 * min(1.0, total_time / 10.0) +
                0.3 * min(1.0, len(sessions) / 5.0) +
                0.4 * interaction_density / 10.0
            ))
        }
    
    def to_feature_vector(
        self,
        features: TemporalFeatures
    ) -> np.ndarray:
        vector = []
        
        vector.append(features.session_features.get('num_sessions', 0))
        vector.append(features.session_features.get('avg_session_length', 0))
        vector.append(features.session_features.get('avg_session_duration_minutes', 0))
        
        vector.append(features.activity_features.get('total_interactions', 0))
        vector.append(features.activity_features.get('avg_time_interval_minutes', 0))
        vector.append(features.activity_features.get('unique_knowledge_points', 0))
        vector.append(features.activity_features.get('kp_diversity_entropy', 0))
        
        vector.append(features.performance_features.get('overall_accuracy', 0))
        vector.append(features.performance_features.get('avg_kp_accuracy', 0))
        vector.append(features.performance_features.get('max_correct_streak', 0))
        vector.append(features.performance_features.get('improvement_trend', 0))
        
        vector.append(features.transition_features.get('persistence_ratio', 0))
        vector.append(features.transition_features.get('exploration_ratio', 0))
        
        vector.append(features.engagement_features.get('total_study_hours', 0))
        vector.append(features.engagement_features.get('engagement_score', 0))
        
        return np.array(vector, dtype=np.float32)
