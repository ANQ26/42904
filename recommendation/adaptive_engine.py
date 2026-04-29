import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict

from .learning_path import LearningPathPlanner, KnowledgeGraph, LearningPath
from .exercise_recommender import ExerciseRecommender, RecommendationResult, Exercise
from .knowledge_gap import KnowledgeGapDetector, GapAnalysisResult


@dataclass
class AdaptiveRecommendation:
    recommendation_type: str
    content: Any
    priority: float
    explanation: str
    estimated_time_minutes: float


class AdaptiveLearningEngine:
    def __init__(
        self,
        num_knowledge_points: int,
        num_students: int = 100,
        num_items: int = 500
    ):
        self.num_knowledge_points = num_knowledge_points
        self.num_students = num_students
        self.num_items = num_items
        
        self.knowledge_graph = KnowledgeGraph(num_knowledge_points)
        self.path_planner = LearningPathPlanner(self.knowledge_graph)
        self.gap_detector = KnowledgeGapDetector(num_knowledge_points)
        self.exercise_recommender = ExerciseRecommender(num_knowledge_points)
        
        self.student_states: Dict[int, np.ndarray] = {}
        self.student_history: Dict[int, List[Dict]] = defaultdict(list)
        
        self._initialize_default_exercises()
        
    def _initialize_default_exercises(self):
        exercise_id = 0
        for kp_id in range(self.num_knowledge_points):
            for difficulty_level in np.linspace(0.2, 0.8, 5):
                exercise = Exercise(
                    exercise_id=exercise_id,
                    knowledge_point=kp_id,
                    difficulty=difficulty_level,
                    estimated_time=15.0 + difficulty_level * 15.0,
                    tags=[f"难度_{'低' if difficulty_level < 0.4 else '中' if difficulty_level < 0.6 else '高'}", f"知识点_{kp_id}"],
                    historical_success_rate=0.7 - difficulty_level * 0.3,
                    discrimination=0.5 + difficulty_level * 0.2
                )
                self.exercise_recommender.add_exercise(exercise)
                exercise_id += 1
                
    def initialize_student(
        self,
        student_id: int,
        initial_mastery: Optional[np.ndarray] = None
    ):
        if initial_mastery is None:
            initial_mastery = np.zeros(self.num_knowledge_points)
            
        self.student_states[student_id] = initial_mastery.copy()
        
    def update_student_state(
        self,
        student_id: int,
        knowledge_point: int,
        correct: bool,
        timestamp: float,
        exercise_id: Optional[int] = None
    ):
        if student_id not in self.student_states:
            self.initialize_student(student_id)
            
        mastery = self.student_states[student_id][knowledge_point]
        
        if correct:
            increment = 0.1 * (1 - mastery)
            new_mastery = min(1.0, mastery + increment)
        else:
            decrement = 0.05 * mastery
            new_mastery = max(0.0, mastery - decrement)
            
        self.student_states[student_id][knowledge_point] = new_mastery
        
        interaction = {
            'knowledge_point': knowledge_point,
            'correct': correct,
            'timestamp': timestamp,
            'exercise_id': exercise_id,
            'previous_mastery': mastery,
            'new_mastery': new_mastery
        }
        self.student_history[student_id].append(interaction)
        
    def get_student_mastery(self, student_id: int) -> np.ndarray:
        if student_id not in self.student_states:
            return np.zeros(self.num_knowledge_points)
        return self.student_states[student_id].copy()
    
    def generate_learning_plan(
        self,
        student_id: int,
        target_kp: Optional[int] = None,
        time_budget_minutes: Optional[float] = None,
        num_recommendations: int = 5
    ) -> Dict[str, Any]:
        current_mastery = self.get_student_mastery(student_id)
        history = self.student_history.get(student_id, [])
        
        gap_analysis = self.gap_detector.detect_gaps(
            current_mastery=current_mastery,
            student_history=history
        )
        
        recommendations = []
        
        if target_kp is not None:
            learning_path = self.path_planner.plan_learning_path(
                current_mastery=current_mastery,
                target_kp=target_kp,
                time_budget_minutes=time_budget_minutes
            )
            
            if learning_path.path:
                recommendations.append(
                    AdaptiveRecommendation(
                        recommendation_type='learning_path',
                        content=learning_path,
                        priority=1.0,
                        explanation=f"为达到知识点 {target_kp} 的学习路径",
                        estimated_time_minutes=learning_path.total_estimated_time
                    )
                )
                
                target_node = learning_path.path[0] if learning_path.path else None
                if target_node:
                    exercises = self.exercise_recommender.recommend_for_knowledge_point(
                        kp_id=target_node.kp_id,
                        current_mastery=target_node.mastery_level,
                        num_recommendations=3,
                        student_history=history
                    )
                    
                    for ex in exercises:
                        recommendations.append(
                            AdaptiveRecommendation(
                                recommendation_type='exercise',
                                content=ex,
                                priority=0.9,
                                explanation=ex.reason,
                                estimated_time_minutes=ex.estimated_time
                            )
                        )
                        
        next_step = self.path_planner.recommend_next_step(
            current_mastery=current_mastery,
            recent_interactions=history[-10:] if history else []
        )
        
        if next_step['recommended_action'] != 'review_mastered':
            recommendations.append(
                AdaptiveRecommendation(
                    recommendation_type='next_step',
                    content=next_step,
                    priority=0.95,
                    explanation=next_step.get('message', '下一步学习建议'),
                    estimated_time_minutes=next_step.get('estimated_time_minutes', 30.0)
                )
            )
            
        personalized_exercises = self.exercise_recommender.recommend_personalized(
            current_mastery=current_mastery,
            num_recommendations=num_recommendations,
            student_history=history,
            recent_interactions=history[-20:] if history else []
        )
        
        for ex in personalized_exercises:
            exists = any(
                r.recommendation_type == 'exercise' and 
                hasattr(r.content, 'exercise_id') and 
                r.content.exercise_id == ex.exercise_id
                for r in recommendations
            )
            if not exists:
                recommendations.append(
                    AdaptiveRecommendation(
                        recommendation_type='exercise',
                        content=ex,
                        priority=ex.score,
                        explanation=ex.reason,
                        estimated_time_minutes=ex.estimated_time
                    )
                )
                
        if gap_analysis.gaps:
            critical_gaps = [g for g in gap_analysis.gaps if g.criticality == 'critical']
            if critical_gaps:
                recommendations.append(
                    AdaptiveRecommendation(
                        recommendation_type='knowledge_gap',
                        content=gap_analysis,
                        priority=0.98,
                        explanation=f"发现 {len(critical_gaps)} 个关键知识缺口需要填补",
                        estimated_time_minutes=len(critical_gaps) * 30.0
                    )
                )
                
        recommendations.sort(key=lambda x: x.priority, reverse=True)
        
        return {
            'student_id': student_id,
            'current_mastery': current_mastery.tolist(),
            'overall_mastery': float(np.mean(current_mastery)),
            'recommendations': [
                {
                    'type': r.recommendation_type,
                    'priority': r.priority,
                    'explanation': r.explanation,
                    'estimated_time_minutes': r.estimated_time_minutes,
                    'content': self._serialize_recommendation(r.content)
                }
                for r in recommendations[:num_recommendations + 3]
            ],
            'gap_analysis': {
                'num_gaps': len(gap_analysis.gaps),
                'critical_gaps': gap_analysis.critical_gap_count,
                'improvement_potential': gap_analysis.improvement_potential
            }
        }
    
    def _serialize_recommendation(self, content: Any) -> Dict:
        if isinstance(content, LearningPath):
            return {
                'path_nodes': [
                    {
                        'kp_id': node.kp_id,
                        'name': node.name,
                        'mastery_level': node.mastery_level,
                        'estimated_time': node.estimated_time
                    }
                    for node in content.path
                ],
                'total_time': content.total_estimated_time,
                'confidence': content.confidence
            }
        elif isinstance(content, RecommendationResult):
            return {
                'exercise_id': content.exercise_id,
                'knowledge_point': content.knowledge_point,
                'score': content.score,
                'difficulty': content.difficulty,
                'tags': content.tags
            }
        elif isinstance(content, GapAnalysisResult):
            return {
                'gaps': [
                    {
                        'kp_id': g.kp_id,
                        'mastery': g.mastery_level,
                        'gap_size': g.gap_size,
                        'criticality': g.criticality,
                        'recommendations': g.recommendations
                    }
                    for g in content.gaps[:5]
                ]
            }
        else:
            return dict(content) if isinstance(content, dict) else str(content)
        
    def get_student_progress_report(
        self,
        student_id: int
    ) -> Dict[str, Any]:
        current_mastery = self.get_student_mastery(student_id)
        history = self.student_history.get(student_id, [])
        
        weak_kps = [
            {'kp_id': i, 'mastery': float(mastery)}
            for i, mastery in enumerate(current_mastery)
            if mastery < 0.6
        ]
        
        strong_kps = [
            {'kp_id': i, 'mastery': float(mastery)}
            for i, mastery in enumerate(current_mastery)
            if mastery >= 0.8
        ]
        
        recent_history = history[-20:] if history else []
        if recent_history:
            recent_accuracy = sum(
                1 for h in recent_history if h.get('correct', False)
            ) / len(recent_history)
        else:
            recent_accuracy = 0.5
            
        if len(history) >= 2:
            start_mastery = history[0].get('previous_mastery', 0.0)
            end_mastery = current_mastery.mean()
            improvement = end_mastery - start_mastery
        else:
            improvement = 0.0
            
        return {
            'student_id': student_id,
            'overall_mastery': float(current_mastery.mean()),
            'std_mastery': float(current_mastery.std()),
            'weak_knowledge_points': sorted(weak_kps, key=lambda x: x['mastery']),
            'strong_knowledge_points': sorted(strong_kps, key=lambda x: x['mastery'], reverse=True),
            'total_interactions': len(history),
            'recent_accuracy': recent_accuracy,
            'improvement_trend': improvement,
            'mastery_distribution': {
                'beginner': int(sum(1 for m in current_mastery if m < 0.3)),
                'developing': int(sum(1 for m in current_mastery if 0.3 <= m < 0.6)),
                'proficient': int(sum(1 for m in current_mastery if 0.6 <= m < 0.8)),
                'expert': int(sum(1 for m in current_mastery if m >= 0.8))
            }
        }
    
    def get_class_progress_report(
        self,
        student_ids: List[int]
    ) -> Dict[str, Any]:
        if not student_ids:
            return {'message': '没有学生数据'}
            
        all_mastery = []
        for student_id in student_ids:
            mastery = self.get_student_mastery(student_id)
            all_mastery.append(mastery)
            
        all_mastery = np.array(all_mastery)
        
        class_avg = all_mastery.mean(axis=0)
        class_std = all_mastery.std(axis=0)
        
        weak_kps_class = [
            {'kp_id': i, 'avg_mastery': float(class_avg[i]), 'std': float(class_std[i])}
            for i in range(self.num_knowledge_points)
            if class_avg[i] < 0.6
        ]
        
        strong_kps_class = [
            {'kp_id': i, 'avg_mastery': float(class_avg[i]), 'std': float(class_std[i])}
            for i in range(self.num_knowledge_points)
            if class_avg[i] >= 0.8
        ]
        
        student_overall_avg = all_mastery.mean(axis=1)
        
        return {
            'num_students': len(student_ids),
            'class_overall_avg': float(student_overall_avg.mean()),
            'class_overall_std': float(student_overall_avg.std()),
            'knowledge_point_avg': class_avg.tolist(),
            'knowledge_point_std': class_std.tolist(),
            'weak_knowledge_points_class': sorted(weak_kps_class, key=lambda x: x['avg_mastery']),
            'strong_knowledge_points_class': sorted(strong_kps_class, key=lambda x: x['avg_mastery'], reverse=True),
            'student_distribution': {
                'below_average': int(sum(1 for avg in student_overall_avg if avg < student_overall_avg.mean() - student_overall_avg.std())),
                'average': int(sum(1 for avg in student_overall_avg if abs(avg - student_overall_avg.mean()) <= student_overall_avg.std())),
                'above_average': int(sum(1 for avg in student_overall_avg if avg > student_overall_avg.mean() + student_overall_avg.std()))
            }
        }
