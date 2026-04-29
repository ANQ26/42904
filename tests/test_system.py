import unittest
import numpy as np
import sys
import os
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from federated_learning import (
    FederatedServer,
    FederatedClient,
    RecommendationModel,
    LearningStateModel,
    PrivacyEngine,
    PrivacyConfig,
    ServerConfig,
    ClientConfig,
    SecureAggregation
)

from temporal_analysis import (
    SequenceEncoder,
    TemporalAttention,
    LearningStateTracker,
    PatternMiner,
    LearningBehaviorAnalyzer,
    DynamicLearningState,
    KnowledgeStateTransition,
    TemporalFeatureExtractor,
    TemporalConfig
)

from recommendation import (
    AdaptiveLearningEngine,
    KnowledgeGapDetector,
    LearningPathPlanner,
    KnowledgeGraph,
    ExerciseRecommender,
    Exercise
)

from visualization import (
    LearningBehaviorAnalyzer as VisBehaviorAnalyzer,
    SessionAnalyzer,
    VisualizationGenerator,
    DashboardDataGenerator,
    ChartType
)


class TestFederatedLearning(unittest.TestCase):
    def setUp(self):
        self.num_students = 10
        self.num_items = 100
        self.num_knowledge_points = 10
        
        self.privacy_config = PrivacyConfig(
            epsilon=1.0,
            delta=1e-5,
            noise_multiplier=0.5,
            max_grad_norm=1.0
        )
        
    def test_recommendation_model(self):
        model = RecommendationModel(
            num_students=self.num_students,
            num_items=self.num_items,
            num_knowledge_points=self.num_knowledge_points
        )
        
        batch_size = 32
        student_ids = np.random.randint(0, self.num_students, batch_size)
        item_ids = np.random.randint(0, self.num_items, batch_size)
        knowledge_ids = np.random.randint(0, self.num_knowledge_points, batch_size)
        
        import torch
        student_tensor = torch.tensor(student_ids, dtype=torch.long)
        item_tensor = torch.tensor(item_ids, dtype=torch.long)
        knowledge_tensor = torch.tensor(knowledge_ids, dtype=torch.long)
        
        outputs = model(student_tensor, item_tensor, knowledge_tensor)
        
        self.assertEqual(outputs.shape, (batch_size, 1))
        self.assertTrue(torch.all(outputs >= 0) and torch.all(outputs <= 1))
        
    def test_learning_state_model(self):
        model = LearningStateModel(
            num_knowledge_points=self.num_knowledge_points
        )
        
        batch_size = 16
        seq_len = 10
        input_dim = 10
        
        sequence = torch.randn(batch_size, seq_len, input_dim)
        knowledge_target = torch.ones(batch_size, self.num_knowledge_points)
        
        mastery, difficulty, prediction = model(sequence, knowledge_target)
        
        self.assertEqual(mastery.shape, (batch_size, self.num_knowledge_points))
        self.assertEqual(difficulty.shape, (batch_size, self.num_knowledge_points))
        self.assertEqual(prediction.shape, (batch_size, self.num_knowledge_points))
        
    def test_privacy_engine(self):
        engine = PrivacyEngine(self.privacy_config)
        
        model = RecommendationModel(
            num_students=self.num_students,
            num_items=self.num_items,
            num_knowledge_points=self.num_knowledge_points
        )
        
        for param in model.parameters():
            param.grad = torch.randn_like(param.data)
            
        total_norm = engine.clip_gradients(model)
        
        self.assertIsInstance(total_norm, float)
        
    def test_secure_aggregation(self):
        num_clients = 3
        client_updates = []
        
        for _ in range(num_clients):
            update = {
                'layer1': torch.randn(10, 10),
                'layer2': torch.randn(10)
            }
            client_updates.append(update)
            
        weights = [1.0, 2.0, 1.0]
        
        aggregated = SecureAggregation.aggregate(client_updates, weights)
        
        self.assertIn('layer1', aggregated)
        self.assertIn('layer2', aggregated)
        
    def test_federated_client(self):
        model = RecommendationModel(
            num_students=self.num_students,
            num_items=self.num_items,
            num_knowledge_points=self.num_knowledge_points
        )
        
        client_config = ClientConfig(
            learning_rate=0.01,
            epochs_per_round=1,
            privacy_enabled=False
        )
        
        client = FederatedClient(
            client_id=1,
            model=model,
            config=client_config,
            privacy_config=self.privacy_config
        )
        
        n_samples = 50
        features = np.random.rand(n_samples, 3)
        features[:, 0] = 1
        features[:, 1] = np.random.randint(0, self.num_items, n_samples)
        features[:, 2] = np.random.randint(0, self.num_knowledge_points, n_samples)
        
        labels = np.random.randint(0, 2, n_samples)
        
        client.load_data(features, labels, protect_privacy=False)
        
        weights = client.get_model_weights()
        
        self.assertIsInstance(weights, dict)
        
    def test_federated_server(self):
        model = RecommendationModel(
            num_students=self.num_students,
            num_items=self.num_items,
            num_knowledge_points=self.num_knowledge_points
        )
        
        server_config = ServerConfig(
            num_rounds=3,
            num_clients_per_round=2
        )
        
        server = FederatedServer(
            model=model,
            config=server_config,
            privacy_config=self.privacy_config
        )
        
        server.register_client(1, 100)
        server.register_client(2, 150)
        
        weights = server.get_global_weights()
        
        self.assertIsInstance(weights, dict)
        self.assertEqual(server.client_data_sizes[1], 100)


class TestTemporalAnalysis(unittest.TestCase):
    def setUp(self):
        self.num_knowledge_points = 10
        
    def test_sequence_encoder(self):
        config = TemporalConfig(
            input_dim=10,
            hidden_dim=64,
            num_layers=2
        )
        
        encoder = SequenceEncoder(config)
        
        batch_size = 8
        seq_len = 20
        input_dim = 10
        
        sequence = torch.randn(batch_size, seq_len, input_dim)
        
        encoded, transformer_out = encoder(sequence)
        
        self.assertEqual(encoded.shape, (batch_size, 64))
        self.assertEqual(transformer_out.shape, (batch_size, seq_len, 64))
        
    def test_temporal_attention(self):
        hidden_dim = 64
        num_heads = 4
        
        attention = TemporalAttention(hidden_dim, num_heads)
        
        batch_size = 8
        seq_len = 20
        
        query = torch.randn(batch_size, 1, hidden_dim)
        key = torch.randn(batch_size, seq_len, hidden_dim)
        value = torch.randn(batch_size, seq_len, hidden_dim)
        
        output, attn_weights = attention(query, key, value)
        
        self.assertEqual(output.shape, (batch_size, 1, hidden_dim))
        self.assertEqual(attn_weights.shape, (batch_size, num_heads, 1, seq_len))
        
    def test_learning_state_tracker(self):
        tracker = LearningStateTracker(
            num_knowledge_points=self.num_knowledge_points,
            hidden_dim=64
        )
        
        batch_size = 4
        seq_len = 15
        
        interaction_sequence = torch.randn(
            batch_size, seq_len, self.num_knowledge_points * 2
        )
        
        mastery, learning_rate, attn_weights = tracker(interaction_sequence)
        
        self.assertEqual(mastery.shape, (batch_size, self.num_knowledge_points))
        self.assertEqual(learning_rate.shape, (batch_size, self.num_knowledge_points))
        
    def test_pattern_miner(self):
        miner = PatternMiner(
            min_support=0.2,
            min_confidence=0.5
        )
        
        transactions = [
            ['A', 'B', 'C'],
            ['A', 'B'],
            ['A', 'C'],
            ['B', 'C'],
            ['A', 'B', 'C']
        ]
        
        patterns = miner.apriori(transactions)
        
        self.assertGreater(len(patterns), 0)
        
        rules = miner.generate_association_rules(patterns, transactions)
        
        self.assertIsInstance(rules, list)
        
    def test_dynamic_learning_state(self):
        state = DynamicLearningState(
            student_id=1,
            num_knowledge_points=self.num_knowledge_points
        )
        
        state.update_state(
            knowledge_point=3,
            correct=True,
            timestamp=datetime.now().timestamp()
        )
        
        state.update_state(
            knowledge_point=3,
            correct=False,
            timestamp=datetime.now().timestamp() + 3600
        )
        
        mastery = state.get_mastery_vector()
        
        self.assertEqual(len(mastery), self.num_knowledge_points)
        
        progress = state.get_learning_progress()
        
        self.assertIn('student_id', progress)
        self.assertEqual(progress['student_id'], 1)
        
    def test_temporal_feature_extractor(self):
        extractor = TemporalFeatureExtractor(
            num_knowledge_points=self.num_knowledge_points
        )
        
        base_time = datetime.now().timestamp()
        interactions = []
        
        for i in range(20):
            interactions.append({
                'knowledge_point': np.random.randint(0, self.num_knowledge_points),
                'correct': np.random.random() > 0.3,
                'timestamp': base_time + i * 1800,
                'action_type': np.random.choice(['practice', 'review', 'assessment'])
            })
            
        features = extractor.extract_all_features(interactions)
        
        self.assertIn('session_features', features.__dict__)
        self.assertIn('activity_features', features.__dict__)
        
        vector = extractor.to_feature_vector(features)
        
        self.assertIsInstance(vector, np.ndarray)


class TestRecommendationEngine(unittest.TestCase):
    def setUp(self):
        self.num_knowledge_points = 10
        self.num_students = 100
        self.num_items = 500
        
    def test_adaptive_learning_engine(self):
        engine = AdaptiveLearningEngine(
            num_knowledge_points=self.num_knowledge_points,
            num_students=self.num_students,
            num_items=self.num_items
        )
        
        engine.initialize_student(
            student_id=1,
            initial_mastery=np.random.random(self.num_knowledge_points) * 0.5
        )
        
        base_time = datetime.now().timestamp()
        for i in range(10):
            engine.update_student_state(
                student_id=1,
                knowledge_point=np.random.randint(0, self.num_knowledge_points),
                correct=np.random.random() > 0.4,
                timestamp=base_time + i * 600
            )
            
        mastery = engine.get_student_mastery(1)
        
        self.assertEqual(len(mastery), self.num_knowledge_points)
        
        recommendations = engine.generate_learning_plan(
            student_id=1,
            num_recommendations=5
        )
        
        self.assertIn('recommendations', recommendations)
        
    def test_knowledge_gap_detector(self):
        detector = KnowledgeGapDetector(
            num_knowledge_points=self.num_knowledge_points,
            mastery_threshold=0.7,
            critical_threshold=0.4
        )
        
        current_mastery = np.array([0.8, 0.6, 0.3, 0.9, 0.5, 0.7, 0.2, 0.8, 0.6, 0.4])
        
        result = detector.detect_gaps(current_mastery=current_mastery)
        
        self.assertGreater(len(result.gaps), 0)
        self.assertGreater(result.critical_gap_count, 0)
        
        chain_analysis = detector.analyze_prerequisite_chain(
            target_kp=5,
            current_mastery=current_mastery
        )
        
        self.assertIn('prerequisite_chain', chain_analysis)
        
    def test_learning_path_planner(self):
        graph = KnowledgeGraph(num_knowledge_points=self.num_knowledge_points)
        
        planner = LearningPathPlanner(knowledge_graph=graph)
        
        current_mastery = np.array([0.9, 0.7, 0.5, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        path = planner.plan_learning_path(
            current_mastery=current_mastery,
            target_kp=7
        )
        
        self.assertIsInstance(path.path, list)
        
        next_step = planner.recommend_next_step(
            current_mastery=current_mastery,
            recent_interactions=[]
        )
        
        self.assertIn('recommended_action', next_step)
        
    def test_exercise_recommender(self):
        recommender = ExerciseRecommender(
            num_knowledge_points=self.num_knowledge_points
        )
        
        for kp in range(self.num_knowledge_points):
            for difficulty in np.linspace(0.2, 0.8, 5):
                exercise = Exercise(
                    exercise_id=kp * 5 + int(difficulty * 10),
                    knowledge_point=kp,
                    difficulty=difficulty,
                    estimated_time=15.0,
                    tags=['basic']
                )
                recommender.add_exercise(exercise)
                
        current_mastery = np.random.random(self.num_knowledge_points)
        
        recommendations = recommender.recommend_personalized(
            current_mastery=current_mastery,
            num_recommendations=10
        )
        
        self.assertGreater(len(recommendations), 0)
        
        kp_recommendations = recommender.recommend_for_knowledge_point(
            kp_id=3,
            current_mastery=0.5,
            num_recommendations=3
        )
        
        self.assertEqual(len(kp_recommendations), 3)


class TestVisualization(unittest.TestCase):
    def setUp(self):
        self.num_knowledge_points = 10
        
    def test_visualization_generator(self):
        generator = VisualizationGenerator(
            num_knowledge_points=self.num_knowledge_points
        )
        
        mastery_levels = np.random.random(self.num_knowledge_points)
        
        chart = generator.generate_mastery_chart(mastery_levels)
        
        self.assertEqual(chart.chart_type, ChartType.BAR)
        self.assertIn('categories', chart.data)
        self.assertIn('series', chart.data)
        
        hour_distribution = {h: np.random.randint(0, 20) for h in range(24)}
        
        time_chart = generator.generate_time_pattern_chart(hour_distribution)
        
        self.assertEqual(time_chart.chart_type, ChartType.BAR)
        
    def test_session_analyzer(self):
        analyzer = SessionAnalyzer(
            session_threshold_minutes=30.0
        )
        
        base_time = datetime.now().timestamp()
        interactions = []
        
        for i in range(30):
            interval = 600 if i % 5 != 0 else 3600
            interactions.append({
                'knowledge_point': np.random.randint(0, self.num_knowledge_points),
                'correct': np.random.random() > 0.3,
                'timestamp': base_time + i * interval
            })
            
        sessions = analyzer.split_into_sessions(interactions)
        
        self.assertGreater(len(sessions), 0)
        
        if sessions:
            metrics = analyzer.analyze_session(sessions[0], session_id=0)
            
            self.assertGreater(metrics.num_interactions, 0)
            
    def test_dashboard_data_generator(self):
        student_states = {
            1: np.random.random(self.num_knowledge_points),
            2: np.random.random(self.num_knowledge_points),
            3: np.random.random(self.num_knowledge_points)
        }
        
        student_history = defaultdict(list)
        base_time = datetime.now().timestamp()
        
        for student_id in student_states.keys():
            for i in range(15):
                student_history[student_id].append({
                    'knowledge_point': np.random.randint(0, self.num_knowledge_points),
                    'correct': np.random.random() > 0.4,
                    'timestamp': base_time + i * 1800
                })
                
        generator = DashboardDataGenerator(
            num_knowledge_points=self.num_knowledge_points,
            student_states=student_states,
            student_history=dict(student_history)
        )
        
        dashboard = generator.generate_student_dashboard(student_id=1)
        
        self.assertEqual(dashboard.student_id, 1)
        self.assertIsNotNone(dashboard.overview)
        self.assertIsNotNone(dashboard.mastery_chart)
        
        class_dashboard = generator.generate_class_dashboard(
            class_id=1,
            student_ids=list(student_states.keys())
        )
        
        self.assertEqual(class_dashboard.class_id, 1)
        self.assertIn('num_students', class_dashboard.overview)


def generate_mock_data():
    print("生成模拟数据进行测试...")
    
    num_students = 5
    num_knowledge_points = 10
    num_interactions_per_student = 50
    
    base_time = datetime.now().timestamp()
    
    engine = AdaptiveLearningEngine(
        num_knowledge_points=num_knowledge_points
    )
    
    for student_id in range(num_students):
        initial_mastery = np.random.random(num_knowledge_points) * 0.4
        
        engine.initialize_student(student_id, initial_mastery)
        
        for i in range(num_interactions_per_student):
            kp = np.random.randint(0, num_knowledge_points)
            
            current_mastery = engine.get_student_mastery(student_id)
            correct_prob = 0.3 + current_mastery[kp] * 0.5
            correct = np.random.random() < correct_prob
            
            engine.update_student_state(
                student_id=student_id,
                knowledge_point=kp,
                correct=correct,
                timestamp=base_time + student_id * 86400 + i * 1800
            )
            
    print(f"生成了 {num_students} 个学生的数据")
    print(f"每个学生 {num_interactions_per_student} 次交互")
    
    return engine


def run_demo():
    print("\n" + "=" * 60)
    print("系统演示")
    print("=" * 60)
    
    engine = generate_mock_data()
    
    print("\n--- 学生进度报告 ---")
    progress = engine.get_student_progress_report(0)
    print(f"学生ID: {progress['student_id']}")
    print(f"整体掌握程度: {progress['overall_mastery']:.1%}")
    print(f"总交互次数: {progress['total_interactions']}")
    print(f"薄弱知识点数量: {len(progress['weak_knowledge_points'])}")
    
    print("\n--- 个性化推荐 ---")
    recommendations = engine.generate_learning_plan(
        student_id=0,
        num_recommendations=3
    )
    
    print(f"整体掌握: {recommendations['overall_mastery']:.1%}")
    print(f"知识缺口数量: {recommendations['gap_analysis']['num_gaps']}")
    
    for rec in recommendations['recommendations'][:3]:
        print(f"\n  类型: {rec['type']}")
        print(f"  说明: {rec['explanation']}")
        print(f"  预计时间: {rec['estimated_time_minutes']} 分钟")
        
    print("\n--- 知识缺口分析 ---")
    current_mastery = engine.get_student_mastery(0)
    gap_detector = KnowledgeGapDetector(num_knowledge_points=10)
    
    gap_analysis = gap_detector.detect_gaps(current_mastery=current_mastery)
    
    print(f"关键缺口数量: {gap_analysis.critical_gap_count}")
    print(f"改进潜力: {gap_analysis.improvement_potential:.1%}")
    
    for gap in gap_analysis.gaps[:3]:
        print(f"\n  知识点 {gap.kp_id}:")
        print(f"    掌握程度: {gap.mastery_level:.1%}")
        print(f"    缺口大小: {gap.gap_size:.1%}")
        print(f"    严重程度: {gap.criticality}")
        
    print("\n" + "=" * 60)
    print("演示完成")
    print("=" * 60)


if __name__ == '__main__':
    print("=" * 60)
    print("联邦学习与时序学习分析 - 校园个性化学习推荐系统")
    print("测试套件")
    print("=" * 60)
    
    run_demo()
    
    print("\n运行单元测试...")
    unittest.main(verbosity=2, exit=False)
