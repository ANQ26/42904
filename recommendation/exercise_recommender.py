import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class Exercise:
    exercise_id: int
    knowledge_point: int
    difficulty: float
    estimated_time: float
    tags: List[str] = field(default_factory=list)
    historical_success_rate: float = 0.5
    discrimination: float = 0.5


@dataclass
class RecommendationResult:
    exercise_id: int
    knowledge_point: int
    score: float
    difficulty: float
    estimated_time: float
    reason: str
    tags: List[str]


class ExerciseRecommender:
    def __init__(
        self,
        num_knowledge_points: int,
        exercises: Optional[Dict[int, Exercise]] = None
    ):
        self.num_knowledge_points = num_knowledge_points
        self.exercises: Dict[int, Exercise] = exercises or {}
        self.kp_to_exercises: Dict[int, List[int]] = defaultdict(list)
        
        for ex_id, ex in self.exercises.items():
            self.kp_to_exercises[ex.knowledge_point].append(ex_id)
            
    def add_exercise(self, exercise: Exercise):
        self.exercises[exercise.exercise_id] = exercise
        self.kp_to_exercises[exercise.knowledge_point].append(exercise.exercise_id)
        
    def recommend_for_knowledge_point(
        self,
        kp_id: int,
        current_mastery: float,
        num_recommendations: int = 5,
        student_history: Optional[List[Dict]] = None
    ) -> List[RecommendationResult]:
        candidate_exercises = self.kp_to_exercises.get(kp_id, [])
        
        if not candidate_exercises:
            return []
            
        scored_exercises = []
        
        for ex_id in candidate_exercises:
            exercise = self.exercises.get(ex_id)
            if not exercise:
                continue
                
            difficulty_score = self._calculate_difficulty_score(
                exercise.difficulty,
                current_mastery
            )
            
            history_score = self._calculate_history_score(
                ex_id,
                student_history
            )
            
            discrimination_score = exercise.discrimination
            
            total_score = (
                difficulty_score * 0.5 +
                history_score * 0.3 +
                discrimination_score * 0.2
            )
            
            reason = self._generate_reason(
                exercise,
                current_mastery,
                difficulty_score,
                history_score
            )
            
            scored_exercises.append(
                RecommendationResult(
                    exercise_id=ex_id,
                    knowledge_point=kp_id,
                    score=total_score,
                    difficulty=exercise.difficulty,
                    estimated_time=exercise.estimated_time,
                    reason=reason,
                    tags=exercise.tags.copy()
                )
            )
            
        scored_exercises.sort(key=lambda x: x.score, reverse=True)
        
        return scored_exercises[:num_recommendations]
    
    def _calculate_difficulty_score(
        self,
        exercise_difficulty: float,
        current_mastery: float
    ) -> float:
        target_difficulty = 0.3 + current_mastery * 0.5
        
        difficulty_diff = abs(exercise_difficulty - target_difficulty)
        
        score = math.exp(-difficulty_diff * 2)
        
        return score
    
    def _calculate_history_score(
        self,
        exercise_id: int,
        student_history: Optional[List[Dict]]
    ) -> float:
        if not student_history:
            return 0.5
            
        relevant_history = [
            h for h in student_history
            if h.get('exercise_id') == exercise_id
        ]
        
        if not relevant_history:
            return 0.5
            
        success_count = sum(1 for h in relevant_history if h.get('correct', False))
        success_rate = success_count / len(relevant_history)
        
        if success_rate >= 0.8:
            return 0.2
        elif success_rate >= 0.5:
            return 0.4
        else:
            return 0.8
    
    def _generate_reason(
        self,
        exercise: Exercise,
        current_mastery: float,
        difficulty_score: float,
        history_score: float
    ) -> str:
        reasons = []
        
        if current_mastery < 0.3:
            if exercise.difficulty < 0.4:
                reasons.append("适合入门学习的基础习题")
            elif exercise.difficulty < 0.6:
                reasons.append("帮助巩固基础的进阶习题")
        elif current_mastery < 0.6:
            if exercise.difficulty < 0.5:
                reasons.append("适合复习巩固的习题")
            else:
                reasons.append("有助于提升能力的挑战性习题")
        else:
            if exercise.difficulty > 0.6:
                reasons.append("适合拓展提升的高难度习题")
            else:
                reasons.append("保持熟练度的复习习题")
                
        if history_score > 0.6:
            reasons.append("需要加强练习的易错习题")
            
        return "；".join(reasons) if reasons else "个性化推荐习题"
    
    def recommend_personalized(
        self,
        current_mastery: np.ndarray,
        num_recommendations: int = 10,
        student_history: Optional[List[Dict]] = None,
        recent_interactions: Optional[List[Dict]] = None
    ) -> List[RecommendationResult]:
        weak_kps = self._identify_weak_knowledge_points(current_mastery)
        recent_kps = self._identify_recent_knowledge_points(recent_interactions)
        
        prioritized_kps = self._prioritize_knowledge_points(
            weak_kps,
            recent_kps,
            current_mastery
        )
        
        all_recommendations = []
        
        for kp_info in prioritized_kps:
            kp_id = kp_info['kp_id']
            priority_weight = kp_info['priority']
            
            kp_recommendations = self.recommend_for_knowledge_point(
                kp_id=kp_id,
                current_mastery=current_mastery[kp_id] if kp_id < len(current_mastery) else 0.5,
                num_recommendations=min(3, num_recommendations),
                student_history=student_history
            )
            
            for rec in kp_recommendations:
                rec.score *= priority_weight
                all_recommendations.append(rec)
                
        all_recommendations.sort(key=lambda x: x.score, reverse=True)
        
        seen = set()
        unique_recommendations = []
        for rec in all_recommendations:
            if rec.exercise_id not in seen:
                seen.add(rec.exercise_id)
                unique_recommendations.append(rec)
                if len(unique_recommendations) >= num_recommendations:
                    break
                    
        return unique_recommendations
    
    def _identify_weak_knowledge_points(
        self,
        current_mastery: np.ndarray,
        threshold: float = 0.6
    ) -> List[Dict]:
        weak_kps = []
        for kp_id, mastery in enumerate(current_mastery):
            if mastery < threshold:
                weak_kps.append({
                    'kp_id': kp_id,
                    'mastery': mastery,
                    'gap': threshold - mastery
                })
                
        weak_kps.sort(key=lambda x: x['gap'], reverse=True)
        return weak_kps
    
    def _identify_recent_knowledge_points(
        self,
        recent_interactions: Optional[List[Dict]],
        lookback: int = 10
    ) -> Dict[int, int]:
        if not recent_interactions:
            return {}
            
        kp_counts = defaultdict(int)
        for interaction in recent_interactions[-lookback:]:
            kp = interaction.get('knowledge_point', 0)
            kp_counts[kp] += 1
            
        return dict(kp_counts)
    
    def _prioritize_knowledge_points(
        self,
        weak_kps: List[Dict],
        recent_kps: Dict[int, int],
        current_mastery: np.ndarray
    ) -> List[Dict]:
        prioritized = []
        
        for weak_info in weak_kps:
            kp_id = weak_info['kp_id']
            gap = weak_info['gap']
            
            recent_count = recent_kps.get(kp_id, 0)
            recency_bonus = min(recent_count * 0.1, 0.3)
            
            priority = gap * 0.6 + recency_bonus + 0.1
            
            prioritized.append({
                'kp_id': kp_id,
                'priority': priority,
                'mastery': weak_info['mastery'],
                'is_weak': True
            })
            
        for kp_id, count in recent_kps.items():
            if kp_id not in [p['kp_id'] for p in prioritized]:
                mastery = current_mastery[kp_id] if kp_id < len(current_mastery) else 0.5
                
                if mastery < 0.8:
                    recency_score = min(count * 0.1, 0.5)
                    improvement_potential = 0.8 - mastery
                    
                    priority = recency_score * 0.5 + improvement_potential * 0.5
                    
                    prioritized.append({
                        'kp_id': kp_id,
                        'priority': priority,
                        'mastery': mastery,
                        'is_weak': False
                    })
                    
        prioritized.sort(key=lambda x: x['priority'], reverse=True)
        return prioritized
    
    def recommend_for_review(
        self,
        current_mastery: np.ndarray,
        mastery_decay: Optional[Dict[int, float]] = None,
        num_recommendations: int = 5
    ) -> List[RecommendationResult]:
        mastery_decay = mastery_decay or {}
        
        review_priorities = []
        for kp_id in range(self.num_knowledge_points):
            mastery = current_mastery[kp_id] if kp_id < len(current_mastery) else 0.5
            decay = mastery_decay.get(kp_id, 0.0)
            
            effective_mastery = mastery * (1 - decay)
            
            if 0.3 <= effective_mastery < 0.8:
                review_urgency = (0.8 - effective_mastery) + decay
                
                review_priorities.append({
                    'kp_id': kp_id,
                    'effective_mastery': effective_mastery,
                    'decay': decay,
                    'urgency': review_urgency
                })
                
        review_priorities.sort(key=lambda x: x['urgency'], reverse=True)
        
        recommendations = []
        for review_info in review_priorities:
            kp_id = review_info['kp_id']
            effective_mastery = review_info['effective_mastery']
            
            kp_recommendations = self.recommend_for_knowledge_point(
                kp_id=kp_id,
                current_mastery=effective_mastery,
                num_recommendations=2
            )
            
            for rec in kp_recommendations:
                rec.score *= review_info['urgency']
                recommendations.append(rec)
                
                if len(recommendations) >= num_recommendations:
                    break
                    
            if len(recommendations) >= num_recommendations:
                break
                
        return recommendations
