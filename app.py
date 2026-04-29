from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import time
from datetime import datetime
from typing import Dict, List, Optional

from federated_learning import (
    FederatedServer, 
    FederatedClient, 
    RecommendationModel,
    LearningStateModel,
    PrivacyConfig,
    ServerConfig,
    ClientConfig
)

from temporal_analysis import (
    LearningBehaviorAnalyzer,
    TemporalFeatureExtractor,
    DynamicLearningState
)

from recommendation import (
    AdaptiveLearningEngine,
    KnowledgeGapDetector,
    LearningPathPlanner,
    KnowledgeGraph
)

from visualization import (
    DashboardDataGenerator,
    VisualizationGenerator,
    ChartType
)

app = Flask(__name__)
CORS(app)

NUM_KNOWLEDGE_POINTS = 10
NUM_STUDENTS = 100
NUM_ITEMS = 500

adaptive_engine = AdaptiveLearningEngine(
    num_knowledge_points=NUM_KNOWLEDGE_POINTS,
    num_students=NUM_STUDENTS,
    num_items=NUM_ITEMS
)

federated_server = None
federated_clients: Dict[int, FederatedClient] = {}

recommendation_model = None
learning_state_model = None


def initialize_federated_learning():
    global federated_server, recommendation_model, learning_state_model
    
    recommendation_model = RecommendationModel(
        num_students=NUM_STUDENTS,
        num_items=NUM_ITEMS,
        num_knowledge_points=NUM_KNOWLEDGE_POINTS
    )
    
    learning_state_model = LearningStateModel(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS
    )
    
    server_config = ServerConfig(
        num_rounds=10,
        num_clients_per_round=5,
        secure_aggregation=True
    )
    
    privacy_config = PrivacyConfig(
        epsilon=1.0,
        delta=1e-5,
        noise_multiplier=1.0,
        clip_gradients=True,
        add_noise=True
    )
    
    federated_server = FederatedServer(
        model=recommendation_model,
        config=server_config,
        privacy_config=privacy_config
    )
    
    for client_id in range(10):
        client_config = ClientConfig(
            learning_rate=0.01,
            epochs_per_round=3,
            privacy_enabled=True
        )
        
        client = FederatedClient(
            client_id=client_id,
            model=RecommendationModel(
                num_students=NUM_STUDENTS,
                num_items=NUM_ITEMS,
                num_knowledge_points=NUM_KNOWLEDGE_POINTS
            ),
            config=client_config,
            privacy_config=privacy_config
        )
        
        federated_clients[client_id] = client
        federated_server.register_client(client_id, data_size=100)


initialize_federated_learning()


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'Federated Learning Recommendation System'
    })


@app.route('/api/student/<int:student_id>/initialize', methods=['POST'])
def initialize_student(student_id: int):
    data = request.get_json() or {}
    initial_mastery = data.get('initial_mastery')
    
    if initial_mastery:
        initial_mastery = np.array(initial_mastery, dtype=np.float32)
    else:
        initial_mastery = np.zeros(NUM_KNOWLEDGE_POINTS, dtype=np.float32)
        
    adaptive_engine.initialize_student(student_id, initial_mastery)
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'initial_mastery': initial_mastery.tolist(),
        'message': 'Student initialized successfully'
    })


@app.route('/api/student/<int:student_id>/progress', methods=['GET'])
def get_student_progress(student_id: int):
    progress = adaptive_engine.get_student_progress_report(student_id)
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'progress': progress
    })


@app.route('/api/student/<int:student_id>/interaction', methods=['POST'])
def record_interaction(student_id: int):
    data = request.get_json()
    
    if not data:
        return jsonify({
            'success': False,
            'error': 'No data provided'
        }), 400
        
    knowledge_point = data.get('knowledge_point')
    correct = data.get('correct')
    timestamp = data.get('timestamp', time.time())
    exercise_id = data.get('exercise_id')
    
    if knowledge_point is None or correct is None:
        return jsonify({
            'success': False,
            'error': 'knowledge_point and correct are required'
        }), 400
        
    adaptive_engine.update_student_state(
        student_id=student_id,
        knowledge_point=knowledge_point,
        correct=correct,
        timestamp=timestamp,
        exercise_id=exercise_id
    )
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'message': 'Interaction recorded successfully',
        'interaction': {
            'knowledge_point': knowledge_point,
            'correct': correct,
            'timestamp': timestamp
        }
    })


@app.route('/api/student/<int:student_id>/recommendations', methods=['GET'])
def get_recommendations(student_id: int):
    target_kp = request.args.get('target_kp', type=int)
    time_budget = request.args.get('time_budget', type=float)
    num_recommendations = request.args.get('num_recommendations', 5, type=int)
    
    recommendations = adaptive_engine.generate_learning_plan(
        student_id=student_id,
        target_kp=target_kp,
        time_budget_minutes=time_budget,
        num_recommendations=num_recommendations
    )
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'recommendations': recommendations
    })


@app.route('/api/student/<int:student_id>/knowledge_gaps', methods=['GET'])
def get_knowledge_gaps(student_id: int):
    current_mastery = adaptive_engine.get_student_mastery(student_id)
    history = adaptive_engine.student_history.get(student_id, [])
    
    gap_detector = KnowledgeGapDetector(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS
    )
    
    gap_analysis = gap_detector.detect_gaps(
        current_mastery=current_mastery,
        student_history=history
    )
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'gap_analysis': {
            'overall_mastery': gap_analysis.overall_mastery,
            'critical_gap_count': gap_analysis.critical_gap_count,
            'improvement_potential': gap_analysis.improvement_potential,
            'remediation_plan': gap_analysis.remediation_plan,
            'gaps': [
                {
                    'kp_id': g.kp_id,
                    'mastery_level': g.mastery_level,
                    'expected_mastery': g.expected_mastery,
                    'gap_size': g.gap_size,
                    'criticality': g.criticality,
                    'impact_analysis': g.impact_analysis,
                    'recommendations': g.recommendations
                }
                for g in gap_analysis.gaps
            ]
        }
    })


@app.route('/api/student/<int:student_id>/learning_path', methods=['GET'])
def get_learning_path(student_id: int):
    target_kp = request.args.get('target_kp', type=int)
    
    if target_kp is None:
        return jsonify({
            'success': False,
            'error': 'target_kp is required'
        }), 400
        
    current_mastery = adaptive_engine.get_student_mastery(student_id)
    
    knowledge_graph = KnowledgeGraph(NUM_KNOWLEDGE_POINTS)
    path_planner = LearningPathPlanner(knowledge_graph)
    
    learning_path = path_planner.plan_learning_path(
        current_mastery=current_mastery,
        target_kp=target_kp
    )
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'target_kp': target_kp,
        'learning_path': {
            'path_nodes': [
                {
                    'kp_id': node.kp_id,
                    'name': node.name,
                    'mastery_level': node.mastery_level,
                    'difficulty': node.difficulty,
                    'prerequisites': node.prerequisites,
                    'estimated_time': node.estimated_time,
                    'importance': node.importance
                }
                for node in learning_path.path
            ],
            'total_estimated_time': learning_path.total_estimated_time,
            'mastery_goal': learning_path.mastery_goal,
            'confidence': learning_path.confidence,
            'metadata': learning_path.metadata
        }
    })


@app.route('/api/student/<int:student_id>/dashboard', methods=['GET'])
def get_student_dashboard(student_id: int):
    student_states = adaptive_engine.student_states
    student_history = adaptive_engine.student_history
    
    dashboard_generator = DashboardDataGenerator(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS,
        student_states=student_states,
        student_history=student_history
    )
    
    recommendations = adaptive_engine.generate_learning_plan(
        student_id=student_id,
        num_recommendations=3
    )
    
    dashboard = dashboard_generator.generate_student_dashboard(
        student_id=student_id,
        recommendations=recommendations.get('recommendations', [])
    )
    
    def chart_to_dict(chart):
        if chart is None:
            return None
        return {
            'chart_type': chart.chart_type.value,
            'title': chart.title,
            'data': chart.data,
            'options': chart.options,
            'description': chart.description
        }
    
    return jsonify({
        'success': True,
        'student_id': student_id,
        'dashboard': {
            'overview': dashboard.overview,
            'mastery_chart': chart_to_dict(dashboard.mastery_chart),
            'learning_curve_chart': chart_to_dict(dashboard.learning_curve_chart),
            'performance_distribution_chart': chart_to_dict(dashboard.performance_distribution_chart),
            'study_time_chart': chart_to_dict(dashboard.study_time_chart),
            'time_pattern_chart': chart_to_dict(dashboard.time_pattern_chart),
            'recent_activities': dashboard.recent_activities,
            'recommendations': dashboard.recommendations,
            'weak_points': dashboard.weak_points,
            'strong_points': dashboard.strong_points
        }
    })


@app.route('/api/class/<int:class_id>/dashboard', methods=['GET'])
def get_class_dashboard(class_id: int):
    student_ids = request.args.getlist('student_ids', type=int)
    
    if not student_ids:
        student_ids = list(adaptive_engine.student_states.keys())[:20]
        
    student_states = adaptive_engine.student_states
    student_history = adaptive_engine.student_history
    
    dashboard_generator = DashboardDataGenerator(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS,
        student_states=student_states,
        student_history=student_history
    )
    
    dashboard = dashboard_generator.generate_class_dashboard(
        class_id=class_id,
        student_ids=student_ids
    )
    
    def chart_to_dict(chart):
        if chart is None:
            return None
        return {
            'chart_type': chart.chart_type.value,
            'title': chart.title,
            'data': chart.data,
            'options': chart.options,
            'description': chart.description
        }
    
    return jsonify({
        'success': True,
        'class_id': class_id,
        'dashboard': {
            'overview': dashboard.overview,
            'class_mastery_chart': chart_to_dict(dashboard.class_mastery_chart),
            'student_distribution_chart': chart_to_dict(dashboard.student_distribution_chart),
            'knowledge_heatmap': chart_to_dict(dashboard.knowledge_heatmap),
            'kp_comparison_chart': chart_to_dict(dashboard.kp_comparison_chart),
            'weak_kps_class': dashboard.weak_kps_class,
            'student_progress': dashboard.student_progress
        }
    })


@app.route('/api/federated/train', methods=['POST'])
def run_federated_training():
    data = request.get_json() or {}
    num_rounds = data.get('num_rounds', 5)
    num_clients = data.get('num_clients', 3)
    
    global federated_server, federated_clients
    
    available_clients = list(federated_clients.keys())[:num_clients]
    
    def client_update_callback(client_id, global_weights):
        client = federated_clients.get(client_id)
        if client is None:
            return None, 0, 0.0
            
        client.set_model_weights(global_weights)
        
        n_samples = 100
        features = np.random.rand(n_samples, 3)
        features[:, 0] = client_id
        features[:, 1] = np.random.randint(0, NUM_ITEMS, n_samples)
        features[:, 2] = np.random.randint(0, NUM_KNOWLEDGE_POINTS, n_samples)
        
        labels = np.random.randint(0, 2, n_samples)
        
        client.load_data(features, labels, protect_privacy=True)
        
        return client.train_local()
    
    training_history = federated_server.run_full_training(
        available_clients=available_clients,
        client_update_callback=client_update_callback,
        num_rounds=num_rounds
    )
    
    global_weights = federated_server.get_global_weights()
    
    recommendation_model.load_state_dict(global_weights)
    
    summary = federated_server.get_training_summary()
    
    return jsonify({
        'success': True,
        'message': 'Federated training completed',
        'num_rounds': num_rounds,
        'num_clients': num_clients,
        'training_summary': summary,
        'privacy_config': {
            'epsilon': federated_server.privacy_config.epsilon,
            'delta': federated_server.privacy_config.delta,
            'secure_aggregation': federated_server.config.secure_aggregation
        }
    })


@app.route('/api/federated/status', methods=['GET'])
def get_federated_status():
    global federated_server
    
    if federated_server is None:
        return jsonify({
            'status': 'not_initialized',
            'message': 'Federated learning server not initialized'
        })
        
    summary = federated_server.get_training_summary()
    
    return jsonify({
        'status': 'running' if federated_server.round_history else 'idle',
        'current_round': federated_server.current_round,
        'registered_clients': len(federated_server.client_data_sizes),
        'training_summary': summary,
        'server_config': {
            'num_rounds': federated_server.config.num_rounds,
            'clients_per_round': federated_server.config.num_clients_per_round,
            'secure_aggregation': federated_server.config.secure_aggregation
        }
    })


@app.route('/api/temporal/analyze', methods=['POST'])
def analyze_temporal_patterns():
    data = request.get_json()
    
    if not data or 'interactions' not in data:
        return jsonify({
            'success': False,
            'error': 'interactions data is required'
        }), 400
        
    interactions = data['interactions']
    
    behavior_analyzer = LearningBehaviorAnalyzer(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS
    )
    
    temporal_patterns = behavior_analyzer.analyze_temporal_patterns(interactions)
    
    knowledge_evolution = behavior_analyzer.analyze_knowledge_evolution(interactions)
    
    feature_extractor = TemporalFeatureExtractor(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS
    )
    
    features = feature_extractor.extract_all_features(interactions)
    feature_vector = feature_extractor.to_feature_vector(features)
    
    return jsonify({
        'success': True,
        'temporal_patterns': temporal_patterns,
        'knowledge_evolution': {
            'num_knowledge_points_learned': knowledge_evolution.get('num_knowledge_points_learned', 0),
            'current_mastery': knowledge_evolution.get('current_mastery', []),
            'fastest_improving': knowledge_evolution.get('fastest_improving'),
            'most_challenging': knowledge_evolution.get('most_challenging')
        },
        'temporal_features': {
            'session_features': features.session_features,
            'activity_features': features.activity_features,
            'performance_features': features.performance_features,
            'transition_features': features.transition_features,
            'engagement_features': features.engagement_features,
            'feature_vector': feature_vector.tolist()
        }
    })


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("联邦学习与时序学习分析 - 校园个性化学习推荐系统")
    print("=" * 60)
    print(f"知识点数量: {NUM_KNOWLEDGE_POINTS}")
    print(f"学生数量: {NUM_STUDENTS}")
    print(f"习题数量: {NUM_ITEMS}")
    print("=" * 60)
    print("API 端点:")
    print("  - GET  /api/health                          健康检查")
    print("  - POST /api/student/<id>/initialize        初始化学生")
    print("  - GET  /api/student/<id>/progress          获取学习进度")
    print("  - POST /api/student/<id>/interaction       记录学习交互")
    print("  - GET  /api/student/<id>/recommendations   获取个性化推荐")
    print("  - GET  /api/student/<id>/knowledge_gaps    获取知识缺口分析")
    print("  - GET  /api/student/<id>/learning_path     获取学习路径规划")
    print("  - GET  /api/student/<id>/dashboard         获取学生仪表盘")
    print("  - GET  /api/class/<id>/dashboard            获取班级仪表盘")
    print("  - POST /api/federated/train                 运行联邦训练")
    print("  - GET  /api/federated/status                获取联邦学习状态")
    print("  - POST /api/temporal/analyze                分析时序模式")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
