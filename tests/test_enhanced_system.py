import unittest
import numpy as np
import sys
import os
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    AdvancedKnowledgePointState,
    ForgettingCurve,
    LearningRateScheduler
)


class TestDatabaseManager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = get_db()
        
    def test_save_and_get_student(self):
        student_id = 99999
        initial_mastery = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3, 0.4, 0.0])
        
        result = self.db.save_student(student_id, initial_mastery)
        self.assertTrue(result)
        
        saved = self.db.get_student(student_id)
        self.assertIsNotNone(saved)
        self.assertEqual(saved['student_id'], student_id)
        
    def test_save_and_get_mastery_state(self):
        student_id = 99998
        kp_id = 3
        
        self.db.save_mastery_state(
            student_id=student_id,
            knowledge_point=kp_id,
            mastery_level=0.65,
            difficulty=0.5,
            attempts=10,
            correct_attempts=7,
            last_attempt_time=time.time(),
            learning_rate=0.15,
            forgetting_rate=0.008,
            consecutive_correct=3,
            consecutive_incorrect=0
        )
        
        state = self.db.get_mastery_state(student_id, kp_id)
        self.assertIsNotNone(state)
        self.assertEqual(state['student_id'], student_id)
        self.assertEqual(state['knowledge_point'], kp_id)
        self.assertAlmostEqual(state['mastery_level'], 0.65, places=2)
        
    def test_save_and_get_interaction(self):
        student_id = 99997
        
        interaction_id = self.db.save_interaction(
            student_id=student_id,
            knowledge_point=5,
            correct=True,
            timestamp=time.time(),
            exercise_id=100,
            previous_mastery=0.4,
            new_mastery=0.5,
            response_time_seconds=15.5,
            item_difficulty=0.6
        )
        
        self.assertGreater(interaction_id, 0)
        
        history = self.db.get_student_history(student_id)
        self.assertGreater(len(history), 0)
        
    def test_log_system_event(self):
        log_id = self.db.log_system_event(
            level='INFO',
            module='TEST',
            message='Test log message',
            details={'test': True, 'value': 123}
        )
        
        self.assertGreater(log_id, 0)
        
    def test_get_all_students(self):
        self.db.save_student(99996, np.zeros(10))
        self.db.save_student(99995, np.zeros(10))
        
        students = self.db.get_all_students()
        self.assertIsInstance(students, list)


class TestSystemLogger(unittest.TestCase):
    def setUp(self):
        self.logger = get_logger()
        
    def test_log_info(self):
        self.logger.info('TEST_MODULE', 'Test info message', {'key': 'value'})
        
    def test_log_warning(self):
        self.logger.warning('TEST_MODULE', 'Test warning message')
        
    def test_log_error(self):
        try:
            raise ValueError('Test error')
        except ValueError:
            self.logger.error('TEST_MODULE', 'Test error with exc_info', exc_info=True)
            
    def test_log_interaction(self):
        self.logger.log_interaction(
            student_id=1,
            knowledge_point=5,
            correct=True,
            previous_mastery=0.5,
            new_mastery=0.6
        )
        
    def test_log_recommendation(self):
        self.logger.log_recommendation(
            student_id=1,
            recommendation_type='exercise',
            priority=0.9,
            content_summary='Test exercise recommendation'
        )


class TestThreadSafeManager(unittest.TestCase):
    def setUp(self):
        self.manager = ThreadSafeManager()
        
    def test_global_lock(self):
        with self.manager.lock_global():
            pass
            
    def test_student_lock(self):
        with self.manager.lock_student(student_id=123):
            pass
            
    def test_read_write_lock(self):
        rw_lock = self.manager.get_rw_lock('test_key')
        
        with rw_lock.read():
            pass
            
        with rw_lock.write():
            pass
            
    def test_synchronized_decorator(self):
        counter = {'value': 0}
        
        @synchronized(lock_or_key=None)
        def increment_counter():
            counter['value'] += 1
            
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(increment_counter) for _ in range(100)]
            for f in as_completed(futures):
                f.result()
                
        self.assertEqual(counter['value'], 100)
        
    def test_concurrent_student_access(self):
        student_id = 999
        
        access_count = {'count': 0}
        
        def access_student():
            with self.manager.lock_student(student_id):
                current = access_count['count']
                time.sleep(0.001)
                access_count['count'] = current + 1
                
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(access_student) for _ in range(50)]
            for f in as_completed(futures):
                f.result()
                
        self.assertEqual(access_count['count'], 50)


class TestDataValidator(unittest.TestCase):
    def setUp(self):
        self.validator = get_validator(num_knowledge_points=10)
        
    def test_validate_student_id_valid(self):
        result = self.validator.validate_student_id(123)
        self.assertTrue(result.valid)
        
    def test_validate_student_id_invalid(self):
        result = self.validator.validate_student_id(-1)
        self.assertFalse(result.valid)
        
        result = self.validator.validate_student_id('invalid')
        self.assertFalse(result.valid)
        
    def test_validate_knowledge_point_valid(self):
        result = self.validator.validate_knowledge_point(5)
        self.assertTrue(result.valid)
        
    def test_validate_knowledge_point_invalid(self):
        result = self.validator.validate_knowledge_point(-1)
        self.assertFalse(result.valid)
        
        result = self.validator.validate_knowledge_point(100)
        self.assertFalse(result.valid)
        
    def test_validate_mastery_level_valid(self):
        result = self.validator.validate_mastery_level(0.5)
        self.assertTrue(result.valid)
        
        result = self.validator.validate_mastery_level(0.0)
        self.assertTrue(result.valid)
        
        result = self.validator.validate_mastery_level(1.0)
        self.assertTrue(result.valid)
        
    def test_validate_mastery_level_invalid(self):
        result = self.validator.validate_mastery_level(-0.1)
        self.assertFalse(result.valid)
        
        result = self.validator.validate_mastery_level(1.1)
        self.assertFalse(result.valid)
        
    def test_validate_correct_flag_valid(self):
        result = self.validator.validate_correct_flag(True)
        self.assertTrue(result.valid)
        
        result = self.validator.validate_correct_flag(False)
        self.assertTrue(result.valid)
        
        result = self.validator.validate_correct_flag(1)
        self.assertTrue(result.valid)
        
        result = self.validator.validate_correct_flag(0)
        self.assertTrue(result.valid)
        
    def test_validate_timestamp_valid(self):
        result = self.validator.validate_timestamp(time.time())
        self.assertTrue(result.valid)
        
    def test_validate_timestamp_invalid(self):
        result = self.validator.validate_timestamp(-100)
        self.assertFalse(result.valid)
        
    def test_validate_interaction_valid(self):
        interaction = {
            'knowledge_point': 3,
            'correct': True,
            'timestamp': time.time()
        }
        
        result = self.validator.validate_interaction(interaction)
        self.assertTrue(result.valid)
        
    def test_validate_interaction_missing_fields(self):
        interaction = {
            'knowledge_point': 3
        }
        
        result = self.validator.validate_interaction(interaction)
        self.assertFalse(result.valid)
        
    def test_validate_interaction_invalid_kp(self):
        interaction = {
            'knowledge_point': 100,
            'correct': True
        }
        
        result = self.validator.validate_interaction(interaction)
        self.assertFalse(result.valid)
        
    def test_validate_and_clean_interaction(self):
        interaction = {
            'knowledge_point': 3.0,
            'correct': 1,
            'timestamp': int(time.time())
        }
        
        is_valid, cleaned, result = self.validator.validate_and_clean_interaction(interaction)
        
        self.assertTrue(is_valid)
        self.assertEqual(cleaned['knowledge_point'], 3)
        self.assertEqual(cleaned['correct'], True)
        self.assertIsInstance(cleaned['timestamp'], float)
        
    def test_validation_error_raise(self):
        result = self.validator.validate_student_id(-1)
        
        with self.assertRaises(ValidationError):
            result.raise_if_invalid()


class TestForgettingCurve(unittest.TestCase):
    def test_calculate_retention(self):
        curve = ForgettingCurve(
            initial_strength=0.8,
            decay_rate=0.01,
            half_life_hours=72.0
        )
        
        retention = curve.calculate_retention(hours_since_last=0, current_strength=0.8)
        self.assertAlmostEqual(retention, 0.8, places=2)
        
        retention_24h = curve.calculate_retention(hours_since_last=24, current_strength=0.8)
        self.assertLess(retention_24h, 0.8)
        self.assertGreater(retention_24h, 0)
        
        retention_72h = curve.calculate_retention(hours_since_last=72, current_strength=0.8)
        self.assertAlmostEqual(retention_72h, 0.4, places=1)
        
    def test_half_life_calculation(self):
        curve = ForgettingCurve(decay_rate=0.01)
        half_life = curve.calculate_half_life(strength=0.8)
        self.assertGreater(half_life, 0)
        
    def test_update_decay_rate(self):
        curve = ForgettingCurve()
        curve.update_decay_rate_from_half_life(half_life_hours=72.0)
        
        expected_decay = np.log(2) / 72.0
        self.assertAlmostEqual(curve.decay_rate, expected_decay, places=5)


class TestLearningRateScheduler(unittest.TestCase):
    def test_calculate_learning_rate(self):
        scheduler = LearningRateScheduler(
            base_rate=0.1,
            min_rate=0.01,
            max_rate=0.5
        )
        
        lr_low_mastery = scheduler.calculate_learning_rate(
            current_mastery=0.2,
            recent_accuracy=0.3,
            consecutive_correct=0,
            consecutive_incorrect=2,
            total_attempts=5
        )
        
        lr_high_mastery = scheduler.calculate_learning_rate(
            current_mastery=0.8,
            recent_accuracy=0.9,
            consecutive_correct=5,
            consecutive_incorrect=0,
            total_attempts=20
        )
        
        self.assertGreater(lr_low_mastery, lr_high_mastery)
        self.assertGreaterEqual(lr_low_mastery, 0.01)
        self.assertLessEqual(lr_low_mastery, 0.5)


class TestAdvancedMasteryModel(unittest.TestCase):
    def setUp(self):
        self.model = AdvancedMasteryModel(
            num_knowledge_points=10,
            base_learning_rate=0.1,
            base_forgetting_rate=0.01
        )
        
    def test_initialization(self):
        self.assertEqual(self.model.num_knowledge_points, 10)
        self.assertEqual(len(self.model.kp_states), 10)
        
    def test_update_mastery_correct(self):
        result = self.model.update_mastery(
            knowledge_point=3,
            correct=True,
            timestamp=time.time()
        )
        
        self.assertIn('new_mastery', result)
        self.assertGreater(result['new_mastery'], 0)
        
        state = self.model.kp_states[3]
        self.assertEqual(state.attempts, 1)
        self.assertEqual(state.correct_attempts, 1)
        
    def test_update_mastery_incorrect(self):
        initial_mastery = 0.5
        
        state = self.model.kp_states[5]
        state.mastery_level = initial_mastery
        state.effective_mastery = initial_mastery
        
        result = self.model.update_mastery(
            knowledge_point=5,
            correct=False,
            timestamp=time.time()
        )
        
        self.assertLessEqual(result['new_mastery'], initial_mastery)
        
    def test_forgetting_effect(self):
        kp_id = 2
        initial_time = time.time()
        
        self.model.update_mastery(
            knowledge_point=kp_id,
            correct=True,
            timestamp=initial_time
        )
        
        state_after_first = self.model.kp_states[kp_id]
        mastery_after_first = state_after_first.mastery_level
        
        later_time = initial_time + 72 * 3600
        
        self.model.update_mastery(
            knowledge_point=kp_id,
            correct=True,
            timestamp=later_time
        )
        
        state_after_second = self.model.kp_states[kp_id]
        effective_before_update = state_after_second.mastery_level
        
        self.assertGreater(mastery_after_first, 0)
        
    def test_get_mastery_vector(self):
        self.model.update_mastery(0, True, time.time())
        self.model.update_mastery(1, True, time.time())
        
        mastery = self.model.get_mastery_vector()
        
        self.assertEqual(len(mastery), 10)
        self.assertIsInstance(mastery, np.ndarray)
        
    def test_get_effective_mastery(self):
        kp_id = 7
        current_time = time.time()
        
        self.model.update_mastery(kp_id, True, current_time)
        
        effective_now = self.model.get_effective_mastery(kp_id, current_time)
        effective_later = self.model.get_effective_mastery(kp_id, current_time + 24 * 3600)
        
        self.assertLessEqual(effective_later, effective_now)
        
    def test_get_review_recommendations(self):
        for i in range(5):
            for _ in range(3):
                self.model.update_mastery(i, True, time.time() - 72 * 3600)
                
        recommendations = self.model.get_review_recommendations(
            current_time=time.time(),
            urgency_threshold=0.0
        )
        
        self.assertIsInstance(recommendations, list)
        
    def test_learning_progress(self):
        for i in range(3):
            for _ in range(5):
                self.model.update_mastery(i, np.random.random() > 0.3, time.time())
                
        progress = self.model.get_learning_progress()
        
        self.assertIn('total_interactions', progress)
        self.assertIn('overall_accuracy', progress)
        self.assertIn('mastered_knowledge_points', progress)


class TestEnhancedIntegration(unittest.TestCase):
    def test_full_student_lifecycle(self):
        from recommendation import EnhancedLearningEngine
        
        engine = EnhancedLearningEngine(
            num_knowledge_points=10,
            num_students=100,
            num_items=500
        )
        
        student_id = 12345
        
        engine.initialize_student(student_id)
        
        base_time = time.time()
        for i in range(20):
            result = engine.update_student_state(
                student_id=student_id,
                knowledge_point=np.random.randint(0, 10),
                correct=np.random.random() > 0.4,
                timestamp=base_time + i * 600
            )
            
            self.assertIn('success', result)
            self.assertTrue(result['success'])
            
        progress = engine.get_student_progress_report(student_id)
        
        self.assertIn('student_id', progress)
        self.assertEqual(progress['student_id'], student_id)
        
        plan = engine.generate_learning_plan(
            student_id=student_id,
            num_recommendations=5
        )
        
        self.assertIn('recommendations', plan)
        
    def test_concurrent_updates(self):
        from recommendation import EnhancedLearningEngine
        
        engine = EnhancedLearningEngine(
            num_knowledge_points=10,
            num_students=100,
            num_items=500
        )
        
        student_ids = [1000, 1001, 1002, 1003, 1004]
        
        for sid in student_ids:
            engine.initialize_student(sid)
            
        def update_student(student_id):
            base_time = time.time()
            for i in range(10):
                engine.update_student_state(
                    student_id=student_id,
                    knowledge_point=np.random.randint(0, 10),
                    correct=np.random.random() > 0.3,
                    timestamp=base_time + i * 60
                )
            return True
            
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(update_student, sid) for sid in student_ids]
            results = [f.result() for f in as_completed(futures)]
            
        self.assertTrue(all(results))
        
        for sid in student_ids:
            progress = engine.get_student_progress_report(sid)
            self.assertEqual(progress['student_id'], sid)


def run_demo():
    print("\n" + "=" * 70)
    print("增强版系统演示")
    print("=" * 70)
    
    print("\n1. 测试数据库持久化...")
    db = get_db()
    
    student_id = 999999
    initial_mastery = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.2, 0.3, 0.4, 0.0])
    
    db.save_student(student_id, initial_mastery)
    print(f"   ✓ 保存学生 {student_id} 数据")
    
    saved = db.get_student(student_id)
    print(f"   ✓ 读取学生数据: student_id={saved['student_id']}")
    
    print("\n2. 测试高级知识点掌握度模型...")
    
    model = AdvancedMasteryModel(num_knowledge_points=10)
    
    base_time = time.time()
    
    for i in range(15):
        kp = np.random.randint(0, 5)
        correct = np.random.random() > 0.3
        result = model.update_mastery(
            knowledge_point=kp,
            correct=correct,
            timestamp=base_time + i * 1800
        )
        
        print(f"   交互 {i+1}: KP={kp}, 正确={correct}, "
              f"掌握度={result['new_mastery']:.3f}, "
              f"学习速率={result['learning_rate_used']:.4f}, "
              f"半衰期={result['half_life_hours']:.1f}小时")
        
    progress = model.get_learning_progress()
    print(f"\n   学习进度: 总交互={progress['total_interactions']}, "
          f"正确率={progress['overall_accuracy']:.1%}")
    
    print("\n3. 测试数据校验...")
    
    validator = get_validator(num_knowledge_points=10)
    
    valid_interaction = {'knowledge_point': 3, 'correct': True}
    result = validator.validate_interaction(valid_interaction)
    print(f"   ✓ 有效交互校验通过: valid={result.valid}")
    
    invalid_interaction = {'knowledge_point': 100, 'correct': 'yes'}
    result = validator.validate_interaction(invalid_interaction)
    print(f"   ✓ 无效交互校验拒绝: valid={result.valid}, 错误数={result.error_count}")
    
    print("\n4. 测试遗忘曲线...")
    
    curve = ForgettingCurve(decay_rate=0.01)
    
    initial_mastery = 0.8
    print(f"   初始掌握度: {initial_mastery}")
    print(f"   24小时后: {curve.calculate_retention(24, initial_mastery):.3f}")
    print(f"   72小时后: {curve.calculate_retention(72, initial_mastery):.3f}")
    print(f"   168小时后(7天): {curve.calculate_retention(168, initial_mastery):.3f}")
    
    print("\n" + "=" * 70)
    print("增强版演示完成")
    print("=" * 70)


if __name__ == '__main__':
    print("=" * 70)
    print("增强版系统测试套件")
    print("=" * 70)
    
    run_demo()
    
    print("\n运行单元测试...\n")
    unittest.main(verbosity=2, exit=False)
