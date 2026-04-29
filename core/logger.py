import logging
import sys
import os
from datetime import datetime
from typing import Dict, Optional, Any
from threading import Lock
from dataclasses import dataclass
import json
import traceback

from .database import get_db


LOG_LEVELS = {
    'DEBUG': logging.DEBUG,
    'INFO': logging.INFO,
    'WARNING': logging.WARNING,
    'ERROR': logging.ERROR,
    'CRITICAL': logging.CRITICAL
}


class SystemLogger:
    _instance = None
    _lock = Lock()
    
    def __new__(cls, name: str = 'LearningSystem', log_level: str = 'INFO'):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, name: str = 'LearningSystem', log_level: str = 'INFO'):
        if self._initialized:
            return
            
        self.name = name
        self.log_level = LOG_LEVELS.get(log_level.upper(), logging.INFO)
        
        self._setup_logger()
        self._initialized = True
        
    def _setup_logger(self):
        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(self.log_level)
        
        if self.logger.handlers:
            return
            
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
        if not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
            
        today = datetime.now().strftime('%Y-%m-%d')
        file_handler = logging.FileHandler(
            os.path.join(log_dir, f'{self.name}_{today}.log'),
            encoding='utf-8'
        )
        file_handler.setLevel(self.log_level)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        self.db_logger = DatabaseLogHandler()
        
    def _log_to_database(self, level: str, module: str, message: str, details: Dict = None):
        try:
            db = get_db()
            db.log_system_event(level, module, message, details)
        except Exception as e:
            self.logger.error(f'Failed to log to database: {e}')
            
    def debug(self, module: str, message: str, details: Dict = None):
        self.logger.debug(f'[{module}] {message}')
        self._log_to_database('DEBUG', module, message, details)
        
    def info(self, module: str, message: str, details: Dict = None):
        self.logger.info(f'[{module}] {message}')
        self._log_to_database('INFO', module, message, details)
        
    def warning(self, module: str, message: str, details: Dict = None):
        self.logger.warning(f'[{module}] {message}')
        self._log_to_database('WARNING', module, message, details)
        
    def error(self, module: str, message: str, details: Dict = None, exc_info: bool = False):
        if exc_info:
            exc_details = traceback.format_exc()
            if details is None:
                details = {}
            details['traceback'] = exc_details
            
        self.logger.error(f'[{module}] {message}', exc_info=exc_info)
        self._log_to_database('ERROR', module, message, details)
        
    def critical(self, module: str, message: str, details: Dict = None):
        self.logger.critical(f'[{module}] {message}')
        self._log_to_database('CRITICAL', module, message, details)
        
    def log_interaction(
        self,
        student_id: int,
        knowledge_point: int,
        correct: bool,
        previous_mastery: float,
        new_mastery: float,
        metadata: Dict = None
    ):
        message = (
            f'Student {student_id} interacted with KP {knowledge_point}: '
            f'{"Correct" if correct else "Incorrect"}. '
            f'Mastery: {previous_mastery:.3f} -> {new_mastery:.3f}'
        )
        
        details = {
            'student_id': student_id,
            'knowledge_point': knowledge_point,
            'correct': correct,
            'previous_mastery': previous_mastery,
            'new_mastery': new_mastery,
            'mastery_change': new_mastery - previous_mastery
        }
        
        if metadata:
            details.update(metadata)
            
        self.info('INTERACTION', message, details)
        
    def log_recommendation(
        self,
        student_id: int,
        recommendation_type: str,
        priority: float,
        content_summary: str
    ):
        message = (
            f'Generated {recommendation_type} recommendation for student {student_id} '
            f'(priority: {priority:.2f}): {content_summary}'
        )
        
        details = {
            'student_id': student_id,
            'recommendation_type': recommendation_type,
            'priority': priority
        }
        
        self.info('RECOMMENDATION', message, details)
        
    def log_federated_update(
        self,
        round_number: int,
        client_id: int,
        sample_count: int,
        loss: float,
        privacy_epsilon: float
    ):
        message = (
            f'Federated round {round_number}: Client {client_id} '
            f'updated with {sample_count} samples. Loss: {loss:.4f}, Epsilon: {privacy_epsilon:.4f}'
        )
        
        details = {
            'round_number': round_number,
            'client_id': client_id,
            'sample_count': sample_count,
            'loss': loss,
            'privacy_epsilon': privacy_epsilon
        }
        
        self.info('FEDERATED', message, details)
        
    def log_session_start(
        self,
        student_id: int,
        session_id: int,
        start_time: float
    ):
        from datetime import datetime
        formatted_time = datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')
        message = f'Student {student_id} started session {session_id} at {formatted_time}'
        
        details = {
            'student_id': student_id,
            'session_id': session_id,
            'start_time': start_time
        }
        
        self.info('SESSION', message, details)
        
    def log_session_end(
        self,
        student_id: int,
        session_id: int,
        duration_minutes: float,
        num_interactions: int,
        avg_accuracy: float
    ):
        message = (
            f'Student {student_id} ended session {session_id}. '
            f'Duration: {duration_minutes:.1f} min, '
            f'Interactions: {num_interactions}, '
            f'Accuracy: {avg_accuracy:.1%}'
        )
        
        details = {
            'student_id': student_id,
            'session_id': session_id,
            'duration_minutes': duration_minutes,
            'num_interactions': num_interactions,
            'avg_accuracy': avg_accuracy
        }
        
        self.info('SESSION', message, details)


class DatabaseLogHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        
    def emit(self, record):
        try:
            db = get_db()
            
            details = {
                'logger_name': record.name,
                'thread': record.threadName,
                'process': record.process
            }
            
            if hasattr(record, 'exc_info') and record.exc_info:
                import traceback
                details['exception'] = traceback.format_exception(*record.exc_info)
                
            db.log_system_event(
                level=record.levelname,
                module=getattr(record, 'module', 'UNKNOWN'),
                message=record.getMessage(),
                details=details
            )
        except Exception:
            pass


def get_logger() -> SystemLogger:
    return SystemLogger()
