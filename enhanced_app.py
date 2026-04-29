from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import time
from datetime import datetime
from typing import Dict, List, Optional
import traceback
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    EnhancedLearningEngine,
    KnowledgeGapDetector,
    LearningPathPlanner,
    KnowledgeGraph
)

from visualization import (
    DashboardDataGenerator,
    VisualizationGenerator,
    ChartType
)

from core import (
    DatabaseManager,
    get_db,
    SystemLogger,
    get_logger,
    ThreadSafeManager,
    DataValidator,
    ValidationError,
    get_validator
)

app = Flask(__name__)
CORS(app)

NUM_KNOWLEDGE_POINTS = 10
NUM_STUDENTS = 100
NUM_ITEMS = 500

db: DatabaseManager = get_db()
logger: SystemLogger = get_logger()
validator: DataValidator = get_validator(NUM_KNOWLEDGE_POINTS)
thread_manager: ThreadSafeManager = ThreadSafeManager()

adaptive_engine: EnhancedLearningEngine = None

federated_server = None
federated_clients: Dict[int, FederatedClient] = {}

recommendation_model = None
learning_state_model = None


def initialize_system():
    global adaptive_engine, federated_server, recommendation_model, learning_state_model
    
    logger.info('SYSTEM', 'Initializing Enhanced Learning System...')
    
    adaptive_engine = EnhancedLearningEngine(
        num_knowledge_points=NUM_KNOWLEDGE_POINTS,
        num_students=NUM_STUDENTS,
        num_items=NUM_ITEMS
    )
    
    initialize_federated_learning()
    
    logger.info('SYSTEM', 'System initialized successfully')


def initialize_federated_learning():
    global federated_server, recommendation_model, learning_state_model
    
    logger.info('FEDERATED', 'Initializing Federated Learning components...')
    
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
        
    logger.info('FEDERATED', f'Initialized {len(federated_clients)} federated clients')


initialize_system()


@app.errorhandler(Exception)
def handle_exception(e):
    logger.error('API', f'Unhandled exception: {str(e)}', exc_info=True)
    
    if isinstance(e, ValidationError):
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e),
            'field': e.field
        }), 400
        
    return jsonify({
        'success': False,
        'error': 'Internal Server Error',
        'message': str(e)
    }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'Enhanced Federated Learning Recommendation System',
        'version': '2.0'
    })


@app.route('/api/student/<int:student_id>/initialize', methods=['POST'])
def initialize_student(student_id: int):
    try:
        data = request.get_json() or {}
        initial_mastery = data.get('initial_mastery')
        
        if initial_mastery:
            initial_mastery = np.array(initial_mastery, dtype=np.float32)
        else:
            initial_mastery = None
            
        adaptive_engine.initialize_student(student_id, initial_mastery)
        
        result_mastery = adaptive_engine.get_student_mastery(student_id)
        
        return jsonify({
            'success': True,
            'student_id': student_id,
            'initial_mastery': result_mastery.tolist(),
            'message': 'Student initialized successfully'
        })
        
    except ValidationError as e:
        logger.warning('API', f'Validation error initializing student {student_id}: {e}')
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to initialize student {student_id}: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Initialization Failed',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/progress', methods=['GET'])
def get_student_progress(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        progress = adaptive_engine.get_student_progress_report(student_id)
        
        return jsonify({
            'success': True,
            'student_id': student_id,
            'progress': progress
        })
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to get progress for student {student_id}: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get progress',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/interaction', methods=['POST'])
def record_interaction(student_id: int):
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No data provided',
                'message': 'Request body is required'
            }), 400
            
        knowledge_point = data.get('knowledge_point')
        correct = data.get('correct')
        timestamp = data.get('timestamp', time.time())
        exercise_id = data.get('exercise_id')
        response_time_seconds = data.get('response_time_seconds')
        item_difficulty = data.get('item_difficulty', 0.5)
        
        if knowledge_point is None or correct is None:
            return jsonify({
                'success': False,
                'error': 'Missing required fields',
                'message': 'knowledge_point and correct are required'
            }), 400
            
        result = adaptive_engine.update_student_state(
            student_id=student_id,
            knowledge_point=knowledge_point,
            correct=correct,
            timestamp=timestamp,
            exercise_id=exercise_id,
            response_time_seconds=response_time_seconds,
            item_difficulty=item_difficulty
        )
        
        return jsonify({
            'success': True,
            'student_id': student_id,
            'message': 'Interaction recorded successfully',
            'interaction': result
        })
        
    except ValidationError as e:
        logger.warning('API', f'Validation error recording interaction: {e}')
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e),
            'field': e.field
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to record interaction: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to record interaction',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/recommendations', methods=['GET'])
def get_recommendations(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        target_kp = request.args.get('target_kp', type=int)
        time_budget = request.args.get('time_budget', type=float)
        num_recommendations = request.args.get('num_recommendations', 5, type=int)
        
        if target_kp is not None:
            kp_validation = validator.validate_knowledge_point(target_kp)
            if not kp_validation.valid:
                logger.warning('API', f'Invalid target_kp: {target_kp}')
                target_kp = None
                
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
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to get recommendations: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get recommendations',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/knowledge_gaps', methods=['GET'])
def get_knowledge_gaps(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        current_mastery = adaptive_engine.get_student_mastery(student_id)
        history = db.get_student_history(student_id)
        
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
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to get knowledge gaps: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get knowledge gaps',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/learning_path', methods=['GET'])
def get_learning_path(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        target_kp = request.args.get('target_kp', type=int)
        
        if target_kp is None:
            return jsonify({
                'success': False,
                'error': 'Missing parameter',
                'message': 'target_kp is required'
            }), 400
            
        kp_validation = validator.validate_knowledge_point(target_kp)
        kp_validation.raise_if_invalid()
        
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
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to get learning path: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get learning path',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/dashboard', methods=['GET'])
def get_student_dashboard(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        student_states = adaptive_engine.student_mastery_models
        history = db.get_student_history(student_id)
        
        dashboard_generator = DashboardDataGenerator(
            num_knowledge_points=NUM_KNOWLEDGE_POINTS,
            student_states={},
            student_history={student_id: history}
        )
        
        recommendations = adaptive_engine.generate_learning_plan(
            student_id=student_id,
            num_recommendations=3
        )
        
        progress = adaptive_engine.get_student_progress_report(student_id)
        
        mastery = adaptive_engine.get_student_mastery(student_id)
        
        viz_generator = VisualizationGenerator(NUM_KNOWLEDGE_POINTS)
        mastery_chart = viz_generator.generate_mastery_chart(mastery)
        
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
                'overview': progress,
                'mastery_chart': chart_to_dict(mastery_chart),
                'recommendations': recommendations.get('recommendations', []),
                'weak_points': progress.get('weak_knowledge_points', []),
                'strong_points': progress.get('strong_knowledge_points', []),
                'review_needed': progress.get('review_needed', 0),
                'review_recommendations': progress.get('review_recommendations', [])
            }
        })
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to get dashboard: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get dashboard',
            'message': str(e)
        }), 500


@app.route('/api/class/<int:class_id>/dashboard', methods=['GET'])
def get_class_dashboard(class_id: int):
    try:
        student_ids = request.args.getlist('student_ids', type=int)
        
        if not student_ids:
            student_ids = db.get_all_students()[:20]
            
        if not student_ids:
            return jsonify({
                'success': False,
                'error': 'No students found',
                'message': 'No student data available'
            }), 404
            
        report = adaptive_engine.get_class_progress_report(student_ids)
        
        return jsonify({
            'success': True,
            'class_id': class_id,
            'dashboard': report
        })
        
    except Exception as e:
        logger.error('API', f'Failed to get class dashboard: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get class dashboard',
            'message': str(e)
        }), 500


@app.route('/api/federated/train', methods=['POST'])
def run_federated_training():
    try:
        data = request.get_json() or {}
        num_rounds = data.get('num_rounds', 5)
        num_clients = data.get('num_clients', 3)
        
        global federated_server, federated_clients
        
        if federated_server is None:
            return jsonify({
                'success': False,
                'error': 'Federated server not initialized'
            }), 500
            
        available_clients = list(federated_clients.keys())[:num_clients]
        
        if not available_clients:
            return jsonify({
                'success': False,
                'error': 'No available clients'
            }), 400
            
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
            
            weights, sample_count, loss = client.train_local()
            
            logger.log_federated_update(
                round_number=federated_server.current_round + 1,
                client_id=client_id,
                sample_count=sample_count,
                loss=loss,
                privacy_epsilon=federated_server.privacy_config.epsilon
            )
            
            return weights, sample_count, loss
            
        training_history = federated_server.run_full_training(
            available_clients=available_clients,
            client_update_callback=client_update_callback,
            num_rounds=num_rounds
        )
        
        global_weights = federated_server.get_global_weights()
        recommendation_model.load_state_dict(global_weights)
        
        summary = federated_server.get_training_summary()
        
        logger.info('FEDERATED', f'Federated training completed: {num_rounds} rounds, {num_clients} clients')
        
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
        
    except Exception as e:
        logger.error('FEDERATED', f'Federated training failed: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Federated training failed',
            'message': str(e)
        }), 500


@app.route('/api/federated/status', methods=['GET'])
def get_federated_status():
    try:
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
            },
            'privacy_config': {
                'epsilon': federated_server.privacy_config.epsilon,
                'delta': federated_server.privacy_config.delta
            }
        })
        
    except Exception as e:
        logger.error('API', f'Failed to get federated status: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get federated status',
            'message': str(e)
        }), 500


@app.route('/api/temporal/analyze', methods=['POST'])
def analyze_temporal_patterns():
    try:
        data = request.get_json()
        
        if not data or 'interactions' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing data',
                'message': 'interactions data is required'
            }), 400
            
        interactions = data['interactions']
        
        if not isinstance(interactions, list):
            return jsonify({
                'success': False,
                'error': 'Invalid data format',
                'message': 'interactions must be a list'
            }), 400
            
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
        
        logger.info('TEMPORAL', f'Analyzed {len(interactions)} interactions for temporal patterns')
        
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
        
    except Exception as e:
        logger.error('API', f'Failed to analyze temporal patterns: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to analyze temporal patterns',
            'message': str(e)
        }), 500


@app.route('/api/student/<int:student_id>/end_session', methods=['POST'])
def end_student_session(student_id: int):
    try:
        validation = validator.validate_student_id(student_id)
        validation.raise_if_invalid()
        
        adaptive_engine.end_session(student_id)
        
        logger.info('SESSION', f'Ended session for student {student_id}')
        
        return jsonify({
            'success': True,
            'student_id': student_id,
            'message': 'Session ended successfully'
        })
        
    except ValidationError as e:
        return jsonify({
            'success': False,
            'error': 'Validation Error',
            'message': str(e)
        }), 400
    except Exception as e:
        logger.error('API', f'Failed to end session: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to end session',
            'message': str(e)
        }), 500


@app.route('/api/students', methods=['GET'])
def get_all_students():
    try:
        student_ids = db.get_all_students()
        
        return jsonify({
            'success': True,
            'student_ids': student_ids,
            'count': len(student_ids)
        })
        
    except Exception as e:
        logger.error('API', f'Failed to get students: {e}', exc_info=True)
        return jsonify({
            'success': False,
            'error': 'Failed to get students',
            'message': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'message': str(error)
    }), 404


@app.errorhandler(400)
def bad_request(error):
    return jsonify({
        'success': False,
        'error': 'Bad request',
        'message': str(error)
    }), 400


if __name__ == '__main__':
    print("=" * 70)
    print("增强版联邦学习与时序学习分析 - 校园个性化学习推荐系统")
    print("=" * 70)
    print(f"知识点数量: {NUM_KNOWLEDGE_POINTS}")
    print(f"学生数量: {NUM_STUDENTS}")
    print(f"习题数量: {NUM_ITEMS}")
    print("=" * 70)
    print("核心增强功能:")
    print("  ✓ 数据库持久化 (SQLite)")
    print("  ✓ 高级日志系统")
    print("  ✓ 线程安全与并发控制")
    print("  ✓ 完整数据校验")
    print("  ✓ 高级知识点掌握度模型 (遗忘曲线、学习速率动态调整)")
    print("  ✓ 会话管理")
    print("=" * 70)
    print("API 端点:")
    print("  - GET  /api/health                          健康检查")
    print("  - GET  /api/students                        获取所有学生")
    print("  - POST /api/student/<id>/initialize        初始化学生")
    print("  - GET  /api/student/<id>/progress          获取学习进度")
    print("  - POST /api/student/<id>/interaction       记录学习交互")
    print("  - POST /api/student/<id>/end_session       结束学习会话")
    print("  - GET  /api/student/<id>/recommendations   获取个性化推荐")
    print("  - GET  /api/student/<id>/knowledge_gaps    获取知识缺口分析")
    print("  - GET  /api/student/<id>/learning_path     获取学习路径规划")
    print("  - GET  /api/student/<id>/dashboard         获取学生仪表盘")
    print("  - GET  /api/class/<id>/dashboard            获取班级仪表盘")
    print("  - POST /api/federated/train                 运行联邦训练")
    print("  - GET  /api/federated/status                获取联邦学习状态")
    print("  - POST /api/temporal/analyze                分析时序模式")
    print("=" * 70)
    
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
