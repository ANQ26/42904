import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from threading import Lock
import numpy as np


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'learning_system.db')


class DatabaseManager:
    _instance = None
    _lock = Lock()
    
    def __new__(cls, db_path: str = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: str = None):
        if self._initialized:
            return
            
        self.db_path = db_path or DB_PATH
        self._local = None
        self._initialized = True
        
        data_dir = os.path.dirname(self.db_path)
        if data_dir and not os.path.exists(data_dir):
            os.makedirs(data_dir, exist_ok=True)
            
        self._init_database()
        
    def _get_connection(self) -> sqlite3.Connection:
        if self._local is None:
            self._local = threading.local()
            
        if not hasattr(self._local, 'connection'):
            self._local.connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                isolation_level=None
            )
            self._local.connection.row_factory = sqlite3.Row
            
        return self._local.connection
    
    @contextmanager
    def get_cursor(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
    
    def _init_database(self):
        with self.get_cursor() as cursor:
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS students (
                    student_id INTEGER PRIMARY KEY,
                    initial_mastery TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS student_mastery (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    knowledge_point INTEGER NOT NULL,
                    mastery_level REAL NOT NULL DEFAULT 0.0,
                    difficulty REAL DEFAULT 0.5,
                    attempts INTEGER DEFAULT 0,
                    correct_attempts INTEGER DEFAULT 0,
                    last_attempt_time TIMESTAMP,
                    learning_rate REAL DEFAULT 0.1,
                    forgetting_rate REAL DEFAULT 0.01,
                    consecutive_correct INTEGER DEFAULT 0,
                    consecutive_incorrect INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (student_id) REFERENCES students(student_id),
                    UNIQUE(student_id, knowledge_point)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    knowledge_point INTEGER NOT NULL,
                    exercise_id INTEGER,
                    correct BOOLEAN NOT NULL,
                    timestamp REAL NOT NULL,
                    previous_mastery REAL,
                    new_mastery REAL,
                    response_time_seconds REAL,
                    item_difficulty REAL DEFAULT 0.5,
                    session_id INTEGER,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL,
                    num_interactions INTEGER DEFAULT 0,
                    avg_accuracy REAL,
                    total_duration_minutes REAL,
                    knowledge_points_covered TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    recommendation_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    priority REAL DEFAULT 0.5,
                    accepted BOOLEAN,
                    timestamp REAL NOT NULL,
                    context TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS federated_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_number INTEGER NOT NULL,
                    client_id INTEGER NOT NULL,
                    sample_count INTEGER,
                    loss REAL,
                    privacy_epsilon REAL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS system_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    level TEXT NOT NULL,
                    module TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_interactions_student ON interactions(student_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON interactions(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_mastery_student ON student_mastery(student_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_sessions_student ON sessions(student_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON system_logs(timestamp)')
            
    def save_student(self, student_id: int, initial_mastery: np.ndarray = None) -> bool:
        try:
            mastery_json = json.dumps(initial_mastery.tolist()) if initial_mastery is not None else None
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT OR REPLACE INTO students (student_id, initial_mastery, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                ''', (student_id, mastery_json))
                
                if initial_mastery is not None:
                    for kp_id, mastery in enumerate(initial_mastery):
                        cursor.execute('''
                            INSERT OR REPLACE INTO student_mastery 
                            (student_id, knowledge_point, mastery_level, updated_at)
                            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                        ''', (student_id, kp_id, float(mastery)))
                        
            return True
        except Exception as e:
            raise
            
    def get_student(self, student_id: int) -> Optional[Dict]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('SELECT * FROM students WHERE student_id = ?', (student_id,))
                row = cursor.fetchone()
                
                if row is None:
                    return None
                    
                return dict(row)
        except Exception as e:
            raise
            
    def get_student_mastery(self, student_id: int, num_knowledge_points: int) -> np.ndarray:
        try:
            mastery = np.zeros(num_knowledge_points, dtype=np.float32)
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT knowledge_point, mastery_level FROM student_mastery
                    WHERE student_id = ?
                ''', (student_id,))
                
                for row in cursor.fetchall():
                    kp_id = row['knowledge_point']
                    if kp_id < num_knowledge_points:
                        mastery[kp_id] = row['mastery_level']
                        
            return mastery
        except Exception as e:
            raise
            
    def save_mastery_state(
        self,
        student_id: int,
        knowledge_point: int,
        mastery_level: float,
        difficulty: float = 0.5,
        attempts: int = 0,
        correct_attempts: int = 0,
        last_attempt_time: float = None,
        learning_rate: float = 0.1,
        forgetting_rate: float = 0.01,
        consecutive_correct: int = 0,
        consecutive_incorrect: int = 0
    ) -> bool:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO student_mastery 
                    (student_id, knowledge_point, mastery_level, difficulty, attempts, 
                     correct_attempts, last_attempt_time, learning_rate, forgetting_rate,
                     consecutive_correct, consecutive_incorrect, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(student_id, knowledge_point) DO UPDATE SET
                        mastery_level = excluded.mastery_level,
                        difficulty = excluded.difficulty,
                        attempts = excluded.attempts,
                        correct_attempts = excluded.correct_attempts,
                        last_attempt_time = excluded.last_attempt_time,
                        learning_rate = excluded.learning_rate,
                        forgetting_rate = excluded.forgetting_rate,
                        consecutive_correct = excluded.consecutive_correct,
                        consecutive_incorrect = excluded.consecutive_incorrect,
                        updated_at = CURRENT_TIMESTAMP
                ''', (
                    student_id, knowledge_point, mastery_level, difficulty,
                    attempts, correct_attempts, last_attempt_time,
                    learning_rate, forgetting_rate,
                    consecutive_correct, consecutive_incorrect
                ))
                
            return True
        except Exception as e:
            raise
            
    def get_mastery_state(self, student_id: int, knowledge_point: int) -> Optional[Dict]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT * FROM student_mastery
                    WHERE student_id = ? AND knowledge_point = ?
                ''', (student_id, knowledge_point))
                
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:
            raise
            
    def save_interaction(
        self,
        student_id: int,
        knowledge_point: int,
        correct: bool,
        timestamp: float,
        exercise_id: int = None,
        previous_mastery: float = None,
        new_mastery: float = None,
        response_time_seconds: float = None,
        item_difficulty: float = 0.5,
        session_id: int = None,
        metadata: Dict = None
    ) -> int:
        try:
            metadata_json = json.dumps(metadata) if metadata else None
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO interactions
                    (student_id, knowledge_point, exercise_id, correct, timestamp,
                     previous_mastery, new_mastery, response_time_seconds,
                     item_difficulty, session_id, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    student_id, knowledge_point, exercise_id, correct, timestamp,
                    previous_mastery, new_mastery, response_time_seconds,
                    item_difficulty, session_id, metadata_json
                ))
                
                return cursor.lastrowid
        except Exception as e:
            raise
            
    def get_student_history(self, student_id: int, limit: int = None) -> List[Dict]:
        try:
            with self.get_cursor() as cursor:
                query = '''
                    SELECT * FROM interactions
                    WHERE student_id = ?
                    ORDER BY timestamp DESC
                '''
                
                if limit:
                    query += f' LIMIT {limit}'
                    
                cursor.execute(query, (student_id,))
                
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            raise
            
    def create_session(
        self,
        student_id: int,
        start_time: float
    ) -> int:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO sessions (student_id, start_time)
                    VALUES (?, ?)
                ''', (student_id, start_time))
                
                return cursor.lastrowid
        except Exception as e:
            raise
            
    def update_session(
        self,
        session_id: int,
        end_time: float = None,
        num_interactions: int = None,
        avg_accuracy: float = None,
        knowledge_points: List[int] = None
    ) -> bool:
        try:
            kp_json = json.dumps(knowledge_points) if knowledge_points else None
            
            with self.get_cursor() as cursor:
                updates = []
                values = []
                
                if end_time is not None:
                    updates.append('end_time = ?')
                    values.append(end_time)
                    
                if num_interactions is not None:
                    updates.append('num_interactions = ?')
                    values.append(num_interactions)
                    
                if avg_accuracy is not None:
                    updates.append('avg_accuracy = ?')
                    values.append(avg_accuracy)
                    
                if kp_json is not None:
                    updates.append('knowledge_points_covered = ?')
                    values.append(kp_json)
                    
                if updates:
                    updates.append('total_duration_minutes = ?')
                    if end_time is not None:
                        cursor.execute('SELECT start_time FROM sessions WHERE id = ?', (session_id,))
                        row = cursor.fetchone()
                        if row:
                            start_time = row['start_time']
                            duration = (end_time - start_time) / 60.0
                            values.append(duration)
                        else:
                            values.append(0)
                    else:
                        values.append(0)
                        
                    values.append(session_id)
                    
                    query = f'UPDATE sessions SET {", ".join(updates)} WHERE id = ?'
                    cursor.execute(query, values)
                    
            return True
        except Exception as e:
            raise
            
    def save_recommendation(
        self,
        student_id: int,
        recommendation_type: str,
        content: Dict,
        priority: float = 0.5,
        context: Dict = None
    ) -> int:
        try:
            content_json = json.dumps(content)
            context_json = json.dumps(context) if context else None
            timestamp = datetime.now().timestamp()
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO recommendations
                    (student_id, recommendation_type, content, priority, timestamp, context)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (student_id, recommendation_type, content_json, priority, timestamp, context_json))
                
                return cursor.lastrowid
        except Exception as e:
            raise
            
    def log_system_event(
        self,
        level: str,
        module: str,
        message: str,
        details: Dict = None
    ) -> int:
        try:
            details_json = json.dumps(details) if details else None
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO system_logs (level, module, message, details)
                    VALUES (?, ?, ?, ?)
                ''', (level.upper(), module, message, details_json))
                
                return cursor.lastrowid
        except Exception as e:
            raise
            
    def get_all_students(self) -> List[int]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('SELECT student_id FROM students ORDER BY student_id')
                return [row['student_id'] for row in cursor.fetchall()]
        except Exception as e:
            raise
            
    def close(self):
        if hasattr(self._local, 'connection'):
            self._local.connection.close()
            delattr(self._local, 'connection')


import threading


def get_db() -> DatabaseManager:
    return DatabaseManager()
