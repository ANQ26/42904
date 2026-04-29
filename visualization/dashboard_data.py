import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime

from .behavior_analyzer import LearningBehaviorAnalyzer, SessionAnalyzer
from .visualization_generator import VisualizationGenerator, ChartData, ChartType


@dataclass
class StudentDashboard:
    student_id: int
    overview: Dict[str, Any]
    mastery_chart: ChartData
    learning_curve_chart: Optional[ChartData]
    performance_distribution_chart: ChartData
    study_time_chart: Optional[ChartData]
    time_pattern_chart: Optional[ChartData]
    recent_activities: List[Dict]
    recommendations: List[Dict]
    weak_points: List[Dict]
    strong_points: List[Dict]


@dataclass
class ClassDashboard:
    class_id: int
    overview: Dict[str, Any]
    class_mastery_chart: ChartData
    student_distribution_chart: ChartData
    knowledge_heatmap: ChartData
    kp_comparison_chart: ChartData
    weak_kps_class: List[Dict]
    student_progress: List[Dict]


class DashboardDataGenerator:
    def __init__(
        self,
        num_knowledge_points: int,
        student_states: Dict[int, np.ndarray],
        student_history: Dict[int, List[Dict]]
    ):
        self.num_knowledge_points = num_knowledge_points
        self.student_states = student_states
        self.student_history = student_history
        
        self.behavior_analyzer = LearningBehaviorAnalyzer(num_knowledge_points)
        self.visualization_generator = VisualizationGenerator(num_knowledge_points)
        self.session_analyzer = SessionAnalyzer()
        
    def generate_student_dashboard(
        self,
        student_id: int,
        class_avg: Optional[np.ndarray] = None,
        recommendations: Optional[List[Dict]] = None
    ) -> StudentDashboard:
        current_mastery = self.student_states.get(
            student_id,
            np.zeros(self.num_knowledge_points)
        )
        
        history = self.student_history.get(student_id, [])
        
        overview = self._generate_student_overview(student_id, current_mastery, history)
        
        mastery_chart = self.visualization_generator.generate_mastery_chart(current_mastery)
        
        learning_curve_chart = self._generate_learning_curve_chart(history)
        
        performance_distribution_chart = self.visualization_generator.generate_performance_distribution_chart(
            history
        )
        
        study_time_chart = self._generate_study_time_chart(history)
        
        time_pattern_chart = self._generate_time_pattern_chart(history)
        
        recent_activities = self._get_recent_activities(history)
        
        weak_points = self._get_weak_points(current_mastery)
        strong_points = self._get_strong_points(current_mastery)
        
        return StudentDashboard(
            student_id=student_id,
            overview=overview,
            mastery_chart=mastery_chart,
            learning_curve_chart=learning_curve_chart,
            performance_distribution_chart=performance_distribution_chart,
            study_time_chart=study_time_chart,
            time_pattern_chart=time_pattern_chart,
            recent_activities=recent_activities,
            recommendations=recommendations or [],
            weak_points=weak_points,
            strong_points=strong_points
        )
    
    def _generate_student_overview(
        self,
        student_id: int,
        current_mastery: np.ndarray,
        history: List[Dict]
    ) -> Dict[str, Any]:
        overall_mastery = float(np.mean(current_mastery))
        
        mastered_count = int(sum(1 for m in current_mastery if m >= 0.7))
        weak_count = int(sum(1 for m in current_mastery if m < 0.4))
        
        total_interactions = len(history)
        
        if history:
            correct_count = sum(1 for h in history if h.get('correct', False))
            accuracy = correct_count / total_interactions if total_interactions > 0 else 0
            
            if len(history) >= 2:
                start_time = history[0].get('timestamp', 0)
                end_time = history[-1].get('timestamp', 0)
                total_study_time = (end_time - start_time) / 3600.0
            else:
                total_study_time = 0.0
        else:
            accuracy = 0.0
            total_study_time = 0.0
            
        sessions = self.session_analyzer.split_into_sessions(history)
        num_sessions = len(sessions)
        
        if num_sessions >= 2:
            recent_sessions = sessions[-3:]
            if recent_sessions:
                session_metrics = [
                    self.session_analyzer.analyze_session(s, i)
                    for i, s in enumerate(recent_sessions)
                ]
                recent_accuracy = np.mean([m.avg_accuracy for m in session_metrics])
            else:
                recent_accuracy = accuracy
        else:
            recent_accuracy = accuracy
            
        improvement_trend = recent_accuracy - accuracy if num_sessions >= 2 else 0.0
        
        return {
            'student_id': student_id,
            'overall_mastery': round(overall_mastery, 3),
            'mastered_knowledge_points': mastered_count,
            'weak_knowledge_points': weak_count,
            'total_interactions': total_interactions,
            'total_accuracy': round(accuracy, 3),
            'recent_accuracy': round(recent_accuracy, 3),
            'total_study_hours': round(total_study_time, 2),
            'num_sessions': num_sessions,
            'improvement_trend': round(improvement_trend, 3),
            'level': self._determine_level(overall_mastery)
        }
    
    def _determine_level(self, mastery: float) -> str:
        if mastery >= 0.8:
            return '专家'
        elif mastery >= 0.6:
            return '熟练'
        elif mastery >= 0.4:
            return '进阶'
        else:
            return '入门'
    
    def _generate_learning_curve_chart(
        self,
        history: List[Dict]
    ) -> Optional[ChartData]:
        if len(history) < 5:
            return None
            
        knowledge_evolution = self.behavior_analyzer.analyze_knowledge_evolution(history)
        
        if not knowledge_evolution.get('knowledge_evolution'):
            return None
            
        target_kp = None
        for kp_data in knowledge_evolution['knowledge_evolution']:
            if kp_data['total_attempts'] >= 5:
                target_kp = kp_data
                break
                
        if target_kp is None:
            return None
            
        return self.visualization_generator.generate_learning_curve_chart(
            timestamps=target_kp['learning_curve_timestamps'],
            mastery_values=target_kp['learning_curve_mastery'],
            knowledge_point=target_kp['kp_id']
        )
    
    def _generate_study_time_chart(
        self,
        history: List[Dict]
    ) -> Optional[ChartData]:
        if not history:
            return None
            
        daily_activities = self.behavior_analyzer.generate_daily_summary(history)
        
        if not daily_activities:
            return None
            
        return self.visualization_generator.generate_study_time_chart(daily_activities)
    
    def _generate_time_pattern_chart(
        self,
        history: List[Dict]
    ) -> Optional[ChartData]:
        if not history:
            return None
            
        temporal_patterns = self.behavior_analyzer.analyze_temporal_patterns(history)
        
        if not temporal_patterns or 'time_pattern' not in temporal_patterns:
            return None
            
        hour_distribution = temporal_patterns['time_pattern'].get('hour_distribution', {})
        
        if not hour_distribution:
            return None
            
        return self.visualization_generator.generate_time_pattern_chart(hour_distribution)
    
    def _get_recent_activities(
        self,
        history: List[Dict],
        limit: int = 10
    ) -> List[Dict]:
        if not history:
            return []
            
        sorted_history = sorted(history, key=lambda x: x.get('timestamp', 0), reverse=True)
        
        recent = []
        for activity in sorted_history[:limit]:
            ts = activity.get('timestamp', 0)
            dt = datetime.fromtimestamp(ts)
            
            recent.append({
                'knowledge_point': activity.get('knowledge_point', 0),
                'correct': activity.get('correct', False),
                'time': dt.strftime('%Y-%m-%d %H:%M'),
                'exercise_id': activity.get('exercise_id')
            })
            
        return recent
    
    def _get_weak_points(
        self,
        current_mastery: np.ndarray,
        limit: int = 5
    ) -> List[Dict]:
        weak_points = []
        for kp_id, mastery in enumerate(current_mastery):
            if mastery < 0.6:
                weak_points.append({
                    'kp_id': kp_id,
                    'mastery': round(mastery, 3),
                    'gap': round(0.7 - mastery, 3),
                    'priority': 'high' if mastery < 0.4 else 'medium'
                })
                
        weak_points.sort(key=lambda x: x['mastery'])
        return weak_points[:limit]
    
    def _get_strong_points(
        self,
        current_mastery: np.ndarray,
        limit: int = 5
    ) -> List[Dict]:
        strong_points = []
        for kp_id, mastery in enumerate(current_mastery):
            if mastery >= 0.7:
                strong_points.append({
                    'kp_id': kp_id,
                    'mastery': round(mastery, 3),
                    'level': 'expert' if mastery >= 0.9 else 'proficient'
                })
                
        strong_points.sort(key=lambda x: x['mastery'], reverse=True)
        return strong_points[:limit]
    
    def generate_class_dashboard(
        self,
        class_id: int,
        student_ids: List[int]
    ) -> ClassDashboard:
        if not student_ids:
            return ClassDashboard(
                class_id=class_id,
                overview={},
                class_mastery_chart=self._create_empty_chart(),
                student_distribution_chart=self._create_empty_chart(),
                knowledge_heatmap=self._create_empty_chart(),
                kp_comparison_chart=self._create_empty_chart(),
                weak_kps_class=[],
                student_progress=[]
            )
            
        all_mastery = []
        for student_id in student_ids:
            mastery = self.student_states.get(
                student_id,
                np.zeros(self.num_knowledge_points)
            )
            all_mastery.append(mastery)
            
        all_mastery = np.array(all_mastery)
        
        class_avg = all_mastery.mean(axis=0)
        class_std = all_mastery.std(axis=0)
        
        student_overall_avg = all_mastery.mean(axis=1)
        class_overall_avg = student_overall_avg.mean()
        class_overall_std = student_overall_avg.std()
        
        overview = {
            'class_id': class_id,
            'num_students': len(student_ids),
            'class_overall_avg': round(class_overall_avg, 3),
            'class_overall_std': round(class_overall_std, 3),
            'knowledge_point_avg': [round(m, 3) for m in class_avg],
            'knowledge_point_std': [round(s, 3) for s in class_std]
        }
        
        class_mastery_chart = self.visualization_generator.generate_mastery_chart(class_avg)
        
        student_distribution_chart = self._generate_student_distribution_chart(student_overall_avg)
        
        sample_students = student_ids[:min(10, len(student_ids))]
        sample_mastery = all_mastery[:len(sample_students)]
        knowledge_heatmap = self.visualization_generator.generate_knowledge_heatmap(
            sample_mastery,
            [f"学生{s}" for s in sample_students]
        )
        
        kp_comparison_chart = self.visualization_generator.generate_kp_comparison_chart(
            class_avg,
            None
        )
        
        weak_kps_class = self._get_class_weak_points(class_avg, class_std)
        
        student_progress = self._get_student_progress_summary(
            student_ids,
            student_overall_avg
        )
        
        return ClassDashboard(
            class_id=class_id,
            overview=overview,
            class_mastery_chart=class_mastery_chart,
            student_distribution_chart=student_distribution_chart,
            knowledge_heatmap=knowledge_heatmap,
            kp_comparison_chart=kp_comparison_chart,
            weak_kps_class=weak_kps_class,
            student_progress=student_progress
        )
    
    def _generate_student_distribution_chart(
        self,
        student_overall_avg: np.ndarray
    ) -> ChartData:
        mean = student_overall_avg.mean()
        std = student_overall_avg.std()
        
        below_avg = sum(1 for avg in student_overall_avg if avg < mean - std)
        avg_range = sum(1 for avg in student_overall_avg if abs(avg - mean) <= std)
        above_avg = sum(1 for avg in student_overall_avg if avg > mean + std)
        
        return ChartData(
            chart_type=ChartType.PIE,
            title='学生成绩分布',
            data={
                'categories': ['低于平均', '平均水平', '高于平均'],
                'series': [
                    {
                        'name': '学生人数',
                        'data': [
                            {'name': '低于平均', 'value': below_avg},
                            {'name': '平均水平', 'value': avg_range},
                            {'name': '高于平均', 'value': above_avg}
                        ]
                    }
                ]
            },
            description=f"平均分: {mean:.1%}, 标准差: {std:.2f}"
        )
    
    def _get_class_weak_points(
        self,
        class_avg: np.ndarray,
        class_std: np.ndarray,
        limit: int = 5
    ) -> List[Dict]:
        weak_kps = []
        for kp_id, (avg, std) in enumerate(zip(class_avg, class_std)):
            if avg < 0.6:
                weak_kps.append({
                    'kp_id': kp_id,
                    'avg_mastery': round(avg, 3),
                    'std_mastery': round(std, 3),
                    'concern_level': 'high' if avg < 0.4 else 'medium'
                })
                
        weak_kps.sort(key=lambda x: x['avg_mastery'])
        return weak_kps[:limit]
    
    def _get_student_progress_summary(
        self,
        student_ids: List[int],
        student_overall_avg: np.ndarray,
        limit: int = 10
    ) -> List[Dict]:
        student_data = []
        for student_id, avg in zip(student_ids, student_overall_avg):
            history = self.student_history.get(student_id, [])
            total_interactions = len(history)
            
            student_data.append({
                'student_id': student_id,
                'overall_mastery': round(avg, 3),
                'total_interactions': total_interactions,
                'level': self._determine_level(avg)
            })
            
        student_data.sort(key=lambda x: x['overall_mastery'], reverse=True)
        return student_data[:limit]
    
    def _create_empty_chart(self) -> ChartData:
        return ChartData(
            chart_type=ChartType.BAR,
            title='暂无数据',
            data={'categories': [], 'series': []},
            description='暂无数据'
        )
