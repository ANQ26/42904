import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime
import time

from .learning_path import LearningPathPlanner, KnowledgeGraph, LearningPath
from .exercise_recommender import ExerciseRecommender, RecommendationResult, Exercise
from .knowledge_gap import KnowledgeGapDetector, GapAnalysisResult

from core import (
    DatabaseManager,
    get_db,
    SystemLogger,
    get_logger,
    ThreadSafeManager,
    synchronized,
    read_lock,
    write_lock,
    DataValidator,
    ValidationError,
    get_validator,
    AdvancedMasteryModel,
    AdvancedKnowledgePointState
)


@dataclass
class AdaptiveRecommendation:
    recommendation_type: str
    content: Any
    priority: float
    explanation: str
    estimated_time_minutes: float


class EnhancedLearningEngine:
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
        
        self.db: DatabaseManager = get_db()
        self.logger: SystemLogger = get_logger()
        self.validator: DataValidator = get_validator(num_knowledge_points)
        self.thread_manager: ThreadSafeManager = ThreadSafeManager()
        
        self.student_mastery_models: Dict[int, AdvancedMasteryModel] = {}
        self.current_sessions: Dict[int, int] = {}
        
        self._initialize_default_exercises()
        
        self.logger.info('ENGINE', f'EnhancedLearningEngine initialized with {num_knowledge_points} knowledge points')
        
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
                
    def _get_or_create_mastery_model(self, student_id: int) -> AdvancedMasteryModel:
        if student_id not in self.student_mastery_models:
            model = AdvancedMasteryModel(self.num_knowledge_points)
            
            db_student = self.db.get_student(student_id)
            if db_student:
                for kp_id in range(self.num_knowledge_points):
                    state = self.db.get_mastery_state(student_id, kp_id)
                    if state:
                        model.initialize_from_db(
                            kp_id=kp_id,
                            mastery_level=state.get('mastery_level', 0.0),
                            attempts=state.get('attempts', 0),
                            correct_attempts=state.get('correct_attempts', 0),
                            last_attempt_time=state.get('last_attempt_time', 0.0),
                            consecutive_correct=state.get('consecutive_correct', 0),
                            consecutive_incorrect=state.get('consecutive_incorrect', 0),
                            half_life_hours=state.get('half_life_hours', 72.0)
                        )
                        
            self.student_mastery_models[student_id] = model
            
        return self.student_mastery_models[student_id]
        
    @synchronized(lock_or_key=None)
    def initialize_student(
        self,
        student_id: int,
        initial_mastery: Optional[np.ndarray] = None
    ) -> bool:
        try:
            validation = self.validator.validate_student_id(student_id)
            validation.raise_if_invalid()
            
            if initial_mastery is not None:
                mastery_validation = self.validator.validate_initial_mastery(
                    initial_mastery, self.num_knowledge_points
                )
                mastery_validation.raise_if_invalid()
            else:
                initial_mastery = np.zeros(self.num_knowledge_points)
                
            self.db.save_student(student_id, initial_mastery)
            
            model = self._get_or_create_mastery_model(student_id)
            for kp_id, mastery in enumerate(initial_mastery):
                if mastery > 0:
                    model.kp_states[kp_id].mastery_level = mastery
                    model.kp_states[kp_id].effective_mastery = mastery
                    
            self.logger.info('STUDENT', f'Initialized student {student_id}', {
                'initial_mastery': initial_mastery.tolist()
            })
            
            return True
            
        except ValidationError as e:
            self.logger.error('VALIDATION', f'Validation error during student initialization: {e}', exc_info=True)
            raise
        except Exception as e:
            self.logger.error('STUDENT', f'Failed to initialize student {student_id}: {e}', exc_info=True)
            raise
            
    @synchronized(lock_or_key=0)
    def update_student_state(
        self,
        student_id: int,
        knowledge_point: int,
        correct: bool,
        timestamp: float = None,
        exercise_id: int = None,
        response_time_seconds: float = None,
        item_difficulty: float = 0.5
    ) -> Dict[str, Any]:
        try:
            if timestamp is None:
                timestamp = time.time()
                
            interaction_data = {
                'knowledge_point': knowledge_point,
                'correct': correct,
                'timestamp': timestamp,
                'exercise_id': exercise_id,
                'response_time_seconds': response_time_seconds,
                'item_difficulty': item_difficulty
            }
            
            is_valid, cleaned, validation = self.validator.validate_and_clean_interaction(interaction_data)
            if not is_valid:
                self.logger.warning('VALIDATION', f'Invalid interaction for student {student_id}', {
                    'errors': [e.message for e in validation.errors]
                })
                validation.raise_if_invalid()
                
            with self.thread_manager.lock_student(student_id, timeout=5.0):
                if student_id not in self.student_mastery_models:
                    self.initialize_student(student_id)
                    
                model = self._get_or_create_mastery_model(student_id)
                
                previous_mastery = model.get_effective_mastery(knowledge_point, timestamp)
                
                result = model.update_mastery(
                    knowledge_point=knowledge_point,
                    correct=cleaned['correct'],
                    timestamp=cleaned['timestamp'],
                    response_time_seconds=cleaned.get('response_time_seconds'),
                    item_difficulty=cleaned.get('item_difficulty', 0.5)
                )
                
                kp_state = model.kp_states[knowledge_point]
                
                self.db.save_mastery_state(
                    student_id=student_id,
                    knowledge_point=knowledge_point,
                    mastery_level=kp_state.mastery_level,
                    difficulty=kp_state.difficulty,
                    attempts=kp_state.attempts,
                    correct_attempts=kp_state.correct_attempts,
                    last_attempt_time=kp_state.last_attempt_time,
                    learning_rate=kp_state.current_learning_rate,
                    forgetting_rate=kp_state.forgetting_rate,
                    consecutive_correct=kp_state.consecutive_correct,
                    consecutive_incorrect=kp_state.consecutive_incorrect
                )
                
                session_id = self.current_sessions.get(student_id)
                if session_id is None:
                    session_id = self.db.create_session(student_id, timestamp)
                    self.current_sessions[student_id] = session_id
                    self.logger.log_session_start(student_id, session_id, timestamp)
                    
                self.db.save_interaction(
                    student_id=student_id,
                    knowledge_point=knowledge_point,
                    correct=cleaned['correct'],
                    timestamp=cleaned['timestamp'],
                    exercise_id=cleaned.get('exercise_id'),
                    previous_mastery=previous_mastery,
                    new_mastery=result['new_mastery'],
                    response_time_seconds=cleaned.get('response_time_seconds'),
                    item_difficulty=cleaned.get('item_difficulty', 0.5),
                    session_id=session_id
                )
                
                self.logger.log_interaction(
                    student_id=student_id,
                    knowledge_point=knowledge_point,
                    correct=cleaned['correct'],
                    previous_mastery=previous_mastery,
                    new_mastery=result['new_mastery'],
                    metadata={
                        'learning_rate': result['learning_rate_used'],
                        'half_life': result['half_life_hours'],
                        'streak': result['consecutive_streak']
                    }
                )
                
                return {
                    'success': True,
                    'student_id': student_id,
                    'knowledge_point': knowledge_point,
                    'correct': cleaned['correct'],
                    'previous_mastery': previous_mastery,
                    'new_mastery': result['new_mastery'],
                    'mastery_change': result['new_mastery'] - previous_mastery,
                    'learning_rate_used': result['learning_rate_used'],
                    'half_life_hours': result['half_life_hours'],
                    'consecutive_streak': result['consecutive_streak']
                }
                
        except ValidationError as e:
            self.logger.error('VALIDATION', f'Validation error during state update: {e}')
            raise
        except Exception as e:
            self.logger.error('ENGINE', f'Failed to update student state: {e}', exc_info=True)
            raise
            
    @read_lock(key='student_data')
    def get_student_mastery(self, student_id: int) -> np.ndarray:
        try:
            validation = self.validator.validate_student_id(student_id)
            validation.raise_if_invalid()
            
            if student_id in self.student_mastery_models:
                return self.student_mastery_models[student_id].get_mastery_vector()
                
            db_mastery = self.db.get_student_mastery(student_id, self.num_knowledge_points)
            return db_mastery
            
        except ValidationError as e:
            self.logger.error('VALIDATION', f'Validation error getting mastery: {e}')
            raise
        except Exception as e:
            self.logger.error('ENGINE', f'Failed to get student mastery: {e}', exc_info=True)
            return np.zeros(self.num_knowledge_points)
            
    def end_session(self, student_id: int):
        if student_id not in self.current_sessions:
            return
            
        session_id = self.current_sessions[student_id]
        
        history = self.db.get_student_history(student_id)
        session_interactions = [h for h in history if h.get('session_id') == session_id]
        
        if session_interactions:
            end_time = max(h['timestamp'] for h in session_interactions)
            num_interactions = len(session_interactions)
            correct_count = sum(1 for h in session_interactions if h['correct'])
            avg_accuracy = correct_count / num_interactions if num_interactions > 0 else 0.0
            
            kps_covered = list(set(h['knowledge_point'] for h in session_interactions))
            
            self.db.update_session(
                session_id=session_id,
                end_time=end_time,
                num_interactions=num_interactions,
                avg_accuracy=avg_accuracy,
                knowledge_points=kps_covered
            )
            
            duration = (end_time - session_interactions[0]['timestamp']) / 60.0
            
            self.logger.log_session_end(
                student_id=student_id,
                session_id=session_id,
                duration_minutes=duration,
                num_interactions=num_interactions,
                avg_accuracy=avg_accuracy
            )
            
        del self.current_sessions[student_id]
        
    @read_lock(key='student_data')
    def generate_learning_plan(
        self,
        student_id: int,
        target_kp: Optional[int] = None,
        time_budget_minutes: Optional[float] = None,
        num_recommendations: int = 5
    ) -> Dict[str, Any]:
        try:
            validation = self.validator.validate_student_id(student_id)
            validation.raise_if_invalid()
            
            if target_kp is not None:
                kp_validation = self.validator.validate_knowledge_point(target_kp)
                if not kp_validation.valid:
                    self.logger.warning('VALIDATION', f'Invalid target KP: {target_kp}')
                    target_kp = None
                    
            if student_id not in self.student_mastery_models:
                db_mastery = self.db.get_student_mastery(student_id, self.num_knowledge_points)
                if np.sum(db_mastery) > 0:
                    self.initialize_student(student_id, db_mastery)
                else:
                    self.initialize_student(student_id)
                    
            model = self._get_or_create_mastery_model(student_id)
            current_mastery = model.get_mastery_vector()
            
            history = self.db.get_student_history(student_id)
            
            review_recommendations = model.get_review_recommendations(
                urgency_threshold=0.2
            )
            
            gap_analysis = self.gap_detector.detect_gaps(
                current_mastery=current_mastery,
                student_history=history
            )
            
            recommendations = []
            
            for review in review_recommendations[:2]:
                recommendations.append(
                    AdaptiveRecommendation(
                        recommendation_type='review',
                        content=review,
                        priority=0.95,
                        explanation=f"需要复习知识点 {review['kp_id']}，遗忘风险较高",
                        estimated_time_minutes=15.0
                    )
                )
                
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
                        priority=0.92,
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
            
            serialized_recs = []
            for r in recommendations[:num_recommendations + 5]:
                rec_dict = {
                    'type': r.recommendation_type,
                    'priority': r.priority,
                    'explanation': r.explanation,
                    'estimated_time_minutes': r.estimated_time_minutes,
                    'content': self._serialize_recommendation(r.content)
                }
                serialized_recs.append(rec_dict)
                
                if r.recommendation_type in ['exercise', 'review', 'learning_path', 'next_step']:
                    self.db.save_recommendation(
                        student_id=student_id,
                        recommendation_type=r.recommendation_type,
                        content=rec_dict['content'],
                        priority=r.priority
                    )
                    
            self.logger.log_recommendation(
                student_id=student_id,
                recommendation_type='learning_plan',
                priority=1.0,
                content_summary=f"{len(serialized_recs)} recommendations generated"
            )
            
            return {
                'student_id': student_id,
                'current_mastery': current_mastery.tolist(),
                'overall_mastery': float(np.mean(current_mastery)),
                'review_needed': len(review_recommendations),
                'recommendations': serialized_recs,
                'gap_analysis': {
                    'num_gaps': len(gap_analysis.gaps),
                    'critical_gaps': gap_analysis.critical_gap_count,
                    'improvement_potential': gap_analysis.improvement_potential
                }
            }
            
        except ValidationError as e:
            self.logger.error('VALIDATION', f'Validation error in learning plan: {e}')
            raise
        except Exception as e:
            self.logger.error('ENGINE', f'Failed to generate learning plan: {e}', exc_info=True)
            raise
            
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
        elif isinstance(content, dict):
            return content
        else:
            return str(content)
            
    def get_student_progress_report(self, student_id: int) -> Dict[str, Any]:
        try:
            validation = self.validator.validate_student_id(student_id)
            validation.raise_if_invalid()
            
            if student_id not in self.student_mastery_models:
                self._get_or_create_mastery_model(student_id)
                
            model = self._get_or_create_mastery_model(student_id)
            current_mastery = model.get_mastery_vector()
            progress = model.get_learning_progress()
            
            history = self.db.get_student_history(student_id, limit=100)
            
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
                
            review_recommendations = model.get_review_recommendations(urgency_threshold=0.1)
            
            return {
                'student_id': student_id,
                'overall_mastery': float(current_mastery.mean()),
                'std_mastery': float(current_mastery.std()),
                'weak_knowledge_points': progress['weak_points_detail'],
                'strong_knowledge_points': progress['strong_points_detail'],
                'total_interactions': progress['total_interactions'],
                'recent_accuracy': recent_accuracy,
                'improvement_trend': improvement,
                'review_needed': len(review_recommendations),
                'review_recommendations': review_recommendations[:5],
                'mastery_distribution': {
                    'beginner': int(sum(1 for m in current_mastery if m < 0.3)),
                    'developing': int(sum(1 for m in current_mastery if 0.3 <= m < 0.6)),
                    'proficient': int(sum(1 for m in current_mastery if 0.6 <= m < 0.8)),
                    'expert': int(sum(1 for m in current_mastery if m >= 0.8))
                },
                'detailed_mastery': {
                    kp_id: state.to_dict()
                    for kp_id, state in model.kp_states.items()
                    if state.attempts > 0
                }
            }
            
        except ValidationError as e:
            self.logger.error('VALIDATION', f'Validation error in progress report: {e}')
            raise
        except Exception as e:
            self.logger.error('ENGINE', f'Failed to get progress report: {e}', exc_info=True)
            raise
            
    def get_class_progress_report(self, student_ids: List[int]) -> Dict[str, Any]:
        if not student_ids:
            return {'message': '没有学生数据'}
            
        all_mastery = []
        for student_id in student_ids:
            try:
                validation = self.validator.validate_student_id(student_id)
                if validation.valid:
                    mastery = self.get_student_mastery(student_id)
                    all_mastery.append(mastery)
            except Exception:
                continue
                
        if not all_mastery:
            return {'message': '没有有效的学生数据'}
            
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
        overall_mean = student_overall_avg.mean()
        overall_std = student_overall_avg.std()
        
        return {
            'num_students': len(student_ids),
            'valid_students': len(all_mastery),
            'class_overall_avg': float(overall_mean),
            'class_overall_std': float(overall_std),
            'knowledge_point_avg': class_avg.tolist(),
            'knowledge_point_std': class_std.tolist(),
            'weak_knowledge_points_class': sorted(weak_kps_class, key=lambda x: x['avg_mastery']),
            'strong_knowledge_points_class': sorted(strong_kps_class, key=lambda x: x['avg_mastery'], reverse=True),
            'student_distribution': {
                'below_average': int(sum(1 for avg in student_overall_avg if avg < overall_mean - overall_std)),
                'average': int(sum(1 for avg in student_overall_avg if abs(avg - overall_mean) <= overall_std)),
                'above_average': int(sum(1 for avg in student_overall_avg if avg > overall_mean + overall_std))
            }
        }
