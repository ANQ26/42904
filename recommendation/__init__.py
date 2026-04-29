"""
个性化推荐引擎模块
提供学习路径规划、智能习题推送、知识点查漏补缺功能
"""
from .learning_path import LearningPathPlanner, PathNode
from .exercise_recommender import ExerciseRecommender, RecommendationResult
from .knowledge_gap import KnowledgeGapDetector, GapAnalysisResult
from .adaptive_engine import AdaptiveLearningEngine
from .enhanced_engine import EnhancedLearningEngine

__all__ = [
    'LearningPathPlanner',
    'PathNode',
    'ExerciseRecommender',
    'RecommendationResult',
    'KnowledgeGapDetector',
    'GapAnalysisResult',
    'AdaptiveLearningEngine',
    'EnhancedLearningEngine'
]
