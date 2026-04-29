from enum import Enum
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict


class ChartType(Enum):
    LINE = 'line'
    BAR = 'bar'
    PIE = 'pie'
    HEATMAP = 'heatmap'
    SCATTER = 'scatter'
    RADAR = 'radar'
    GAUGE = 'gauge'
    AREA = 'area'


@dataclass
class ChartData:
    chart_type: ChartType
    title: str
    data: Dict[str, Any]
    options: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


class VisualizationGenerator:
    def __init__(self, num_knowledge_points: int):
        self.num_knowledge_points = num_knowledge_points
        
    def generate_mastery_chart(
        self,
        mastery_levels: np.ndarray,
        threshold: float = 0.7
    ) -> ChartData:
        categories = [f"知识点{i}" for i in range(self.num_knowledge_points)]
        
        mastery_data = [
            {'name': cat, 'value': float(level), 'status': 'mastered' if level >= threshold else 'developing'}
            for cat, level in zip(categories, mastery_levels)
        ]
        
        sorted_data = sorted(mastery_data, key=lambda x: x['value'])
        
        mastered_count = sum(1 for level in mastery_levels if level >= threshold)
        developing_count = len(mastery_levels) - mastered_count
        
        return ChartData(
            chart_type=ChartType.BAR,
            title='知识点掌握情况',
            data={
                'categories': [d['name'] for d in sorted_data],
                'series': [
                    {
                        'name': '掌握程度',
                        'data': [d['value'] for d in sorted_data],
                        'status': [d['status'] for d in sorted_data]
                    }
                ],
                'threshold': threshold
            },
            options={
                'yAxis': {'min': 0, 'max': 1},
                'threshold_line': threshold
            },
            description=f"已掌握 {mastered_count} 个知识点，{developing_count} 个知识点需要加强"
        )
    
    def generate_learning_curve_chart(
        self,
        timestamps: List[float],
        mastery_values: List[float],
        knowledge_point: int
    ) -> ChartData:
        formatted_timestamps = []
        for ts in timestamps:
            from datetime import datetime
            dt = datetime.fromtimestamp(ts)
            formatted_timestamps.append(dt.strftime('%m-%d %H:%M'))
            
        return ChartData(
            chart_type=ChartType.LINE,
            title=f'知识点{knowledge_point}学习曲线',
            data={
                'categories': formatted_timestamps,
                'series': [
                    {
                        'name': '掌握程度',
                        'data': [float(v) for v in mastery_values],
                        'smooth': True
                    }
                ]
            },
            options={
                'yAxis': {'min': 0, 'max': 1},
                'tooltip': {'trigger': 'axis'}
            },
            description='展示知识点掌握程度随时间的变化趋势'
        )
    
    def generate_performance_distribution_chart(
        self,
        interactions: List[Dict]
    ) -> ChartData:
        if not interactions:
            return ChartData(
                chart_type=ChartType.PIE,
                title='练习表现分布',
                data={'categories': [], 'series': []},
                description='暂无数据'
            )
            
        correct_count = sum(1 for h in interactions if h.get('correct', False))
        incorrect_count = len(interactions) - correct_count
        
        accuracy = correct_count / len(interactions) if interactions else 0
        
        return ChartData(
            chart_type=ChartType.PIE,
            title='练习表现分布',
            data={
                'categories': ['正确', '错误'],
                'series': [
                    {
                        'name': '次数',
                        'data': [
                            {'name': '正确', 'value': correct_count},
                            {'name': '错误', 'value': incorrect_count}
                        ]
                    }
                ]
            },
            options={
                'colors': ['#52c41a', '#ff4d4f']
            },
            description=f"总正确率: {accuracy:.1%}"
        )
    
    def generate_study_time_chart(
        self,
        daily_activities: List[Any]
    ) -> ChartData:
        if not daily_activities:
            return ChartData(
                chart_type=ChartType.BAR,
                title='每日学习时长',
                data={'categories': [], 'series': []},
                description='暂无数据'
            )
            
        dates = [a.date for a in daily_activities]
        study_times = [a.total_study_time_minutes for a in daily_activities]
        interaction_counts = [a.num_interactions for a in daily_activities]
        
        return ChartData(
            chart_type=ChartType.AREA,
            title='每日学习时长统计',
            data={
                'categories': dates,
                'series': [
                    {
                        'name': '学习时长(分钟)',
                        'data': [float(t) for t in study_times],
                        'type': 'bar'
                    },
                    {
                        'name': '练习次数',
                        'data': interaction_counts,
                        'type': 'line'
                    }
                ]
            },
            options={
                'yAxis': [
                    {'name': '时长(分钟)'},
                    {'name': '次数', 'opposite': True}
                ]
            },
            description=f"总学习时长: {sum(study_times):.0f} 分钟"
        )
    
    def generate_knowledge_heatmap(
        self,
        mastery_matrix: np.ndarray,
        student_ids: List[int] = None
    ) -> ChartData:
        if mastery_matrix.ndim == 1:
            mastery_matrix = mastery_matrix.reshape(1, -1)
            
        num_students = mastery_matrix.shape[0]
        num_kps = mastery_matrix.shape[1]
        
        if student_ids is None:
            student_ids = [f"学生{i}" for i in range(num_students)]
            
        kp_labels = [f"KP{i}" for i in range(num_kps)]
        
        heatmap_data = []
        for i in range(num_students):
            for j in range(num_kps):
                heatmap_data.append({
                    'student': student_ids[i],
                    'knowledge_point': kp_labels[j],
                    'value': float(mastery_matrix[i, j])
                })
                
        return ChartData(
            chart_type=ChartType.HEATMAP,
            title='知识点掌握热力图',
            data={
                'xAxis': kp_labels,
                'yAxis': student_ids,
                'series': heatmap_data
            },
            options={
                'visualMap': {
                    'min': 0,
                    'max': 1,
                    'colors': ['#ff4d4f', '#faad14', '#52c41a']
                }
            },
            description='展示不同学生对各知识点的掌握程度'
        )
    
    def generate_session_efficiency_chart(
        self,
        session_metrics: List[Any]
    ) -> ChartData:
        if not session_metrics:
            return ChartData(
                chart_type=ChartType.SCATTER,
                title='学习效率分析',
                data={'categories': [], 'series': []},
                description='暂无数据'
            )
            
        session_ids = [m.session_id for m in session_metrics]
        durations = [m.duration_minutes for m in session_metrics]
        accuracies = [m.avg_accuracy for m in session_metrics]
        efficiencies = [m.session_efficiency for m in session_metrics]
        
        scatter_data = []
        for i, (dur, acc, eff) in enumerate(zip(durations, accuracies, efficiencies)):
            scatter_data.append({
                'name': f"会话{i}",
                'x': float(dur),
                'y': float(acc),
                'efficiency': float(eff),
                'size': max(10, int(eff * 30))
            })
            
        return ChartData(
            chart_type=ChartType.SCATTER,
            title='学习效率散点图',
            data={
                'series': [
                    {
                        'name': '学习会话',
                        'data': scatter_data
                    }
                ]
            },
            options={
                'xAxis': {'name': '学习时长(分钟)'},
                'yAxis': {'name': '正确率', 'min': 0, 'max': 1},
                'tooltip': {'trigger': 'item'}
            },
            description='分析各学习会话的时长与正确率关系'
        )
    
    def generate_time_pattern_chart(
        self,
        hour_distribution: Dict[int, int]
    ) -> ChartData:
        if not hour_distribution:
            return ChartData(
                chart_type=ChartType.BAR,
                title='学习时间分布',
                data={'categories': [], 'series': []},
                description='暂无数据'
            )
            
        hours = list(range(24))
        counts = [hour_distribution.get(h, 0) for h in hours]
        
        return ChartData(
            chart_type=ChartType.BAR,
            title='每日学习时间分布',
            data={
                'categories': [f"{h}:00" for h in hours],
                'series': [
                    {
                        'name': '学习次数',
                        'data': counts
                    }
                ]
            },
            options={
                'xAxis': {'name': '时间'},
                'yAxis': {'name': '次数'}
            },
            description='展示一天中不同时段的学习活动分布'
        )
    
    def generate_kp_comparison_chart(
        self,
        mastery_levels: np.ndarray,
        class_avg: Optional[np.ndarray] = None
    ) -> ChartData:
        categories = [f"知识点{i}" for i in range(self.num_knowledge_points)]
        
        series = [
            {
                'name': '个人掌握',
                'data': [float(m) for m in mastery_levels],
                'type': 'bar'
            }
        ]
        
        if class_avg is not None and len(class_avg) == self.num_knowledge_points:
            series.append({
                'name': '班级平均',
                'data': [float(m) for m in class_avg],
                'type': 'line'
            })
            
        return ChartData(
            chart_type=ChartType.BAR,
            title='知识点掌握对比',
            data={
                'categories': categories,
                'series': series
            },
            options={
                'yAxis': {'min': 0, 'max': 1},
                'legend': {'data': ['个人掌握', '班级平均']}
            },
            description='个人知识点掌握与班级平均对比'
        )
    
    def generate_progress_gauge(
        self,
        current_progress: float,
        target: float = 1.0
    ) -> ChartData:
        percentage = min(100, max(0, current_progress / target * 100))
        
        return ChartData(
            chart_type=ChartType.GAUGE,
            title='学习进度',
            data={
                'series': [
                    {
                        'name': '进度',
                        'data': [
                            {'name': '完成度', 'value': float(percentage)}
                        ]
                    }
                ]
            },
            options={
                'radialAxis': {
                    'max': 100,
                    'ticks': {'display': True},
                    'labels': {'display': True}
                }
            },
            description=f"当前学习进度: {percentage:.1f}%"
        )
