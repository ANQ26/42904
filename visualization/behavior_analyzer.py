import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
from datetime import datetime
from scipy import stats


@dataclass
class SessionMetrics:
    session_id: int
    start_time: float
    end_time: float
    duration_minutes: float
    num_interactions: int
    knowledge_points_covered: List[int]
    avg_accuracy: float
    time_per_interaction: float
    session_efficiency: float


@dataclass
class DailyActivity:
    date: str
    total_study_time_minutes: float
    num_sessions: int
    num_interactions: int
    accuracy: float
    knowledge_points_studied: List[int]


class SessionAnalyzer:
    def __init__(
        self,
        session_threshold_minutes: float = 30.0,
        min_session_interactions: int = 3
    ):
        self.session_threshold = session_threshold_minutes * 60
        self.min_session_interactions = min_session_interactions
        
    def split_into_sessions(
        self,
        interactions: List[Dict]
    ) -> List[List[Dict]]:
        if not interactions:
            return []
            
        sorted_interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        sessions = []
        current_session = [sorted_interactions[0]]
        
        for interaction in sorted_interactions[1:]:
            prev_time = current_session[-1].get('timestamp', 0)
            current_time = interaction.get('timestamp', 0)
            
            time_diff = current_time - prev_time
            
            if time_diff > self.session_threshold:
                if len(current_session) >= self.min_session_interactions:
                    sessions.append(current_session)
                current_session = [interaction]
            else:
                current_session.append(interaction)
                
        if len(current_session) >= self.min_session_interactions:
            sessions.append(current_session)
            
        return sessions
    
    def analyze_session(
        self,
        session: List[Dict],
        session_id: int = 0
    ) -> SessionMetrics:
        if not session:
            return SessionMetrics(
                session_id=session_id,
                start_time=0,
                end_time=0,
                duration_minutes=0,
                num_interactions=0,
                knowledge_points_covered=[],
                avg_accuracy=0,
                time_per_interaction=0,
                session_efficiency=0
            )
            
        sorted_session = sorted(session, key=lambda x: x.get('timestamp', 0))
        
        start_time = sorted_session[0].get('timestamp', 0)
        end_time = sorted_session[-1].get('timestamp', 0)
        duration_minutes = (end_time - start_time) / 60.0
        
        num_interactions = len(sorted_session)
        
        kps_covered = list(set(
            h.get('knowledge_point', 0) for h in sorted_session
        ))
        
        correct_count = sum(1 for h in sorted_session if h.get('correct', False))
        avg_accuracy = correct_count / num_interactions if num_interactions > 0 else 0
        
        time_per_interaction = duration_minutes / num_interactions if num_interactions > 0 else 0
        
        if num_interactions >= 5:
            first_half = sorted_session[:num_interactions // 2]
            second_half = sorted_session[num_interactions // 2:]
            
            first_accuracy = sum(1 for h in first_half if h.get('correct', False)) / len(first_half)
            second_accuracy = sum(1 for h in second_half if h.get('correct', False)) / len(second_half)
            
            improvement = second_accuracy - first_accuracy
        else:
            improvement = 0
            
        session_efficiency = avg_accuracy * 0.6 + (1 + improvement) * 0.2 + (num_interactions / 20) * 0.2
        
        return SessionMetrics(
            session_id=session_id,
            start_time=start_time,
            end_time=end_time,
            duration_minutes=duration_minutes,
            num_interactions=num_interactions,
            knowledge_points_covered=kps_covered,
            avg_accuracy=avg_accuracy,
            time_per_interaction=time_per_interaction,
            session_efficiency=min(1.0, session_efficiency)
        )
    
    def analyze_all_sessions(
        self,
        interactions: List[Dict]
    ) -> List[SessionMetrics]:
        sessions = self.split_into_sessions(interactions)
        
        metrics_list = []
        for i, session in enumerate(sessions):
            metrics = self.analyze_session(session, session_id=i)
            metrics_list.append(metrics)
            
        return metrics_list


class LearningBehaviorAnalyzer:
    def __init__(
        self,
        num_knowledge_points: int
    ):
        self.num_knowledge_points = num_knowledge_points
        self.session_analyzer = SessionAnalyzer()
        
    def analyze_temporal_patterns(
        self,
        interactions: List[Dict]
    ) -> Dict[str, Any]:
        if not interactions:
            return {'message': '没有学习数据'}
            
        sorted_interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        timestamps = [h.get('timestamp', 0) for h in sorted_interactions]
        
        if len(timestamps) >= 2:
            time_intervals = np.diff(timestamps) / 60.0
        else:
            time_intervals = np.array([0])
            
        hour_distribution = defaultdict(int)
        day_distribution = defaultdict(int)
        
        for ts in timestamps:
            dt = datetime.fromtimestamp(ts)
            hour_distribution[dt.hour] += 1
            day_distribution[dt.weekday()] += 1
            
        peak_hours = [
            hour for hour, count in hour_distribution.items()
            if count >= np.mean(list(hour_distribution.values())) * 1.5
        ]
        
        time_of_day_pattern = self._categorize_time_pattern(hour_distribution)
        
        session_metrics = self.session_analyzer.analyze_all_sessions(interactions)
        
        if session_metrics:
            avg_session_duration = np.mean([m.duration_minutes for m in session_metrics])
            avg_session_accuracy = np.mean([m.avg_accuracy for m in session_metrics])
            avg_session_efficiency = np.mean([m.session_efficiency for m in session_metrics])
            
            if len(session_metrics) >= 2:
                duration_trend = self._calculate_trend(
                    [m.duration_minutes for m in session_metrics]
                )
                accuracy_trend = self._calculate_trend(
                    [m.avg_accuracy for m in session_metrics]
                )
            else:
                duration_trend = 0
                accuracy_trend = 0
        else:
            avg_session_duration = 0
            avg_session_accuracy = 0
            avg_session_efficiency = 0
            duration_trend = 0
            accuracy_trend = 0
            
        return {
            'total_interactions': len(interactions),
            'time_pattern': {
                'time_of_day_category': time_of_day_pattern,
                'peak_hours': sorted(peak_hours),
                'hour_distribution': dict(hour_distribution),
                'day_distribution': dict(day_distribution)
            },
            'interval_statistics': {
                'avg_interval_minutes': float(np.mean(time_intervals)),
                'std_interval_minutes': float(np.std(time_intervals)),
                'median_interval_minutes': float(np.median(time_intervals))
            },
            'session_statistics': {
                'num_sessions': len(session_metrics),
                'avg_session_duration_minutes': float(avg_session_duration),
                'avg_session_accuracy': float(avg_session_accuracy),
                'avg_session_efficiency': float(avg_session_efficiency),
                'duration_trend': duration_trend,
                'accuracy_trend': accuracy_trend
            }
        }
    
    def _categorize_time_pattern(
        self,
        hour_distribution: Dict[int, int]
    ) -> str:
        if not hour_distribution:
            return '无规律'
            
        morning_count = sum(hour_distribution.get(h, 0) for h in range(6, 12))
        afternoon_count = sum(hour_distribution.get(h, 0) for h in range(12, 18))
        evening_count = sum(hour_distribution.get(h, 0) for h in range(18, 24))
        night_count = sum(hour_distribution.get(h, 0) for h in range(0, 6))
        
        total = morning_count + afternoon_count + evening_count + night_count
        
        if total == 0:
            return '无规律'
            
        patterns = {
            'morning': morning_count / total,
            'afternoon': afternoon_count / total,
            'evening': evening_count / total,
            'night': night_count / total
        }
        
        max_pattern = max(patterns, key=patterns.get)
        max_ratio = patterns[max_pattern]
        
        if max_ratio >= 0.5:
            if max_pattern == 'morning':
                return '早起型'
            elif max_pattern == 'afternoon':
                return '午后型'
            elif max_pattern == 'evening':
                return '晚间型'
            else:
                return '夜猫子型'
        else:
            return '分散型'
        
    def _calculate_trend(self, values: List[float]) -> float:
        if len(values) < 2:
            return 0.0
            
        x = np.arange(len(values))
        y = np.array(values)
        
        slope, _, r_value, _, _ = stats.linregress(x, y)
        
        return slope * r_value
    
    def analyze_knowledge_evolution(
        self,
        interactions: List[Dict],
        mastery_history: Optional[List[np.ndarray]] = None
    ) -> Dict[str, Any]:
        if not interactions:
            return {'message': '没有学习数据'}
            
        sorted_interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        kp_progress = defaultdict(lambda: {
            'timestamps': [],
            'mastery': [],
            'correct': [],
            'attempts': 0,
            'correct_count': 0
        })
        
        current_mastery = np.zeros(self.num_knowledge_points)
        
        for interaction in sorted_interactions:
            kp = interaction.get('knowledge_point', 0)
            correct = interaction.get('correct', False)
            timestamp = interaction.get('timestamp', 0)
            
            kp_progress[kp]['timestamps'].append(timestamp)
            kp_progress[kp]['attempts'] += 1
            kp_progress[kp]['correct_count'] += 1 if correct else 0
            kp_progress[kp]['correct'].append(1 if correct else 0)
            
            if correct:
                increment = 0.1 * (1 - current_mastery[kp])
                current_mastery[kp] = min(1.0, current_mastery[kp] + increment)
            else:
                decrement = 0.05 * current_mastery[kp]
                current_mastery[kp] = max(0.0, current_mastery[kp] - decrement)
                
            kp_progress[kp]['mastery'].append(current_mastery[kp])
            
        evolution_data = []
        for kp, data in kp_progress.items():
            if data['attempts'] >= 3:
                window = 5
                accuracies = data['correct']
                if len(accuracies) >= window:
                    first_accuracy = np.mean(accuracies[:window])
                    last_accuracy = np.mean(accuracies[-window:])
                    improvement = last_accuracy - first_accuracy
                else:
                    improvement = 0
                    
                evolution_data.append({
                    'kp_id': kp,
                    'total_attempts': data['attempts'],
                    'overall_accuracy': data['correct_count'] / data['attempts'],
                    'improvement': improvement,
                    'final_mastery': data['mastery'][-1] if data['mastery'] else 0,
                    'learning_curve_timestamps': data['timestamps'],
                    'learning_curve_mastery': data['mastery']
                })
                
        return {
            'num_knowledge_points_learned': len(kp_progress),
            'knowledge_evolution': evolution_data,
            'current_mastery': current_mastery.tolist(),
            'fastest_improving': self._find_fastest_improving(evolution_data),
            'most_challenging': self._find_most_challenging(evolution_data)
        }
    
    def _find_fastest_improving(
        self,
        evolution_data: List[Dict]
    ) -> Optional[Dict]:
        if not evolution_data:
            return None
            
        sorted_by_improvement = sorted(
            evolution_data,
            key=lambda x: x['improvement'],
            reverse=True
        )
        
        return sorted_by_improvement[0] if sorted_by_improvement[0]['improvement'] > 0 else None
    
    def _find_most_challenging(
        self,
        evolution_data: List[Dict]
    ) -> Optional[Dict]:
        if not evolution_data:
            return None
            
        challenging = [
            data for data in evolution_data
            if data['overall_accuracy'] < 0.6 or data['improvement'] < 0
        ]
        
        if challenging:
            challenging.sort(key=lambda x: (x['overall_accuracy'], -x['total_attempts']))
            return challenging[0]
            
        return None
    
    def generate_daily_summary(
        self,
        interactions: List[Dict]
    ) -> List[DailyActivity]:
        if not interactions:
            return []
            
        daily_data = defaultdict(list)
        
        for interaction in interactions:
            ts = interaction.get('timestamp', 0)
            dt = datetime.fromtimestamp(ts)
            date_key = dt.strftime('%Y-%m-%d')
            daily_data[date_key].append(interaction)
            
        daily_activities = []
        
        for date_key, day_interactions in sorted(daily_data.items()):
            sorted_day = sorted(day_interactions, key=lambda x: x.get('timestamp', 0))
            
            start_time = sorted_day[0].get('timestamp', 0)
            end_time = sorted_day[-1].get('timestamp', 0)
            total_time = (end_time - start_time) / 60.0
            
            sessions = self.session_analyzer.split_into_sessions(day_interactions)
            
            correct_count = sum(1 for h in day_interactions if h.get('correct', False))
            accuracy = correct_count / len(day_interactions) if day_interactions else 0
            
            kps_studied = list(set(
                h.get('knowledge_point', 0) for h in day_interactions
            ))
            
            daily_activities.append(DailyActivity(
                date=date_key,
                total_study_time_minutes=total_time,
                num_sessions=len(sessions),
                num_interactions=len(day_interactions),
                accuracy=accuracy,
                knowledge_points_studied=kps_studied
            ))
            
        return daily_activities
