import threading
from typing import Dict, Any, Optional, Callable, TypeVar
from contextlib import contextmanager
from functools import wraps
from collections import defaultdict
import time


T = TypeVar('T')


class ReadWriteLock:
    def __init__(self):
        self._lock = threading.Lock()
        self._read_ready = threading.Condition(self._lock)
        self._readers = 0
        self._writers = 0
        self._write_waiters = 0
        
    @contextmanager
    def read(self):
        with self._lock:
            while self._writers > 0 or self._write_waiters > 0:
                self._read_ready.wait()
            self._readers += 1
            
        try:
            yield
        finally:
            with self._lock:
                self._readers -= 1
                if self._readers == 0:
                    self._read_ready.notify_all()
                    
    @contextmanager
    def write(self):
        with self._lock:
            self._write_waiters += 1
            while self._readers > 0 or self._writers > 0:
                self._read_ready.wait()
            self._write_waiters -= 1
            self._writers += 1
            
        try:
            yield
        finally:
            with self._lock:
                self._writers -= 1
                self._read_ready.notify_all()


class ThreadSafeManager:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self._global_lock = threading.RLock()
        self._rw_locks: Dict[str, ReadWriteLock] = defaultdict(ReadWriteLock)
        self._student_locks: Dict[int, threading.RLock] = defaultdict(threading.RLock)
        self._initialized = True
        
    def get_global_lock(self) -> threading.RLock:
        return self._global_lock
    
    def get_student_lock(self, student_id: int) -> threading.RLock:
        return self._student_locks[student_id]
    
    def get_rw_lock(self, key: str) -> ReadWriteLock:
        return self._rw_locks[key]
    
    @contextmanager
    def lock_student(self, student_id: int, timeout: float = None):
        lock = self.get_student_lock(student_id)
        if timeout:
            acquired = lock.acquire(timeout=timeout)
            if not acquired:
                raise TimeoutError(f'Failed to acquire lock for student {student_id} within {timeout} seconds')
        else:
            lock.acquire()
            
        try:
            yield
        finally:
            lock.release()
    
    @contextmanager
    def lock_global(self, timeout: float = None):
        if timeout:
            acquired = self._global_lock.acquire(timeout=timeout)
            if not acquired:
                raise TimeoutError(f'Failed to acquire global lock within {timeout} seconds')
        else:
            self._global_lock.acquire()
            
        try:
            yield
        finally:
            self._global_lock.release()


def synchronized(lock_or_key=None, timeout: float = None):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            manager = ThreadSafeManager()
            
            if lock_or_key is None:
                lock = manager.get_global_lock()
            elif isinstance(lock_or_key, int):
                lock = manager.get_student_lock(lock_or_key)
            elif isinstance(lock_or_key, str):
                lock = manager.get_rw_lock(lock_or_key).write()
                with lock:
                    return func(*args, **kwargs)
            else:
                lock = lock_or_key
                
            if timeout:
                acquired = lock.acquire(timeout=timeout)
                if not acquired:
                    raise TimeoutError(f'Failed to acquire lock within {timeout} seconds')
            else:
                lock.acquire()
                
            try:
                return func(*args, **kwargs)
            finally:
                if hasattr(lock, 'release'):
                    lock.release()
                    
        return wrapper
    return decorator


def read_lock(key: str):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            manager = ThreadSafeManager()
            rw_lock = manager.get_rw_lock(key)
            
            with rw_lock.read():
                return func(*args, **kwargs)
                
        return wrapper
    return decorator


def write_lock(key: str):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            manager = ThreadSafeManager()
            rw_lock = manager.get_rw_lock(key)
            
            with rw_lock.write():
                return func(*args, **kwargs)
                
        return wrapper
    return decorator


class ThreadSafeDict:
    def __init__(self):
        self._data: Dict[Any, Any] = {}
        self._lock = threading.RLock()
        
    def __getitem__(self, key: Any) -> Any:
        with self._lock:
            return self._data[key]
            
    def __setitem__(self, key: Any, value: Any):
        with self._lock:
            self._data[key] = value
            
    def __delitem__(self, key: Any):
        with self._lock:
            del self._data[key]
            
    def __contains__(self, key: Any) -> bool:
        with self._lock:
            return key in self._data
            
    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)
            
    def keys(self):
        with self._lock:
            return list(self._data.keys())
            
    def values(self):
        with self._lock:
            return list(self._data.values())
            
    def items(self):
        with self._lock:
            return list(self._data.items())
            
    def update(self, other: Dict):
        with self._lock:
            self._data.update(other)
            
    def clear(self):
        with self._lock:
            self._data.clear()
            
    def __len__(self):
        with self._lock:
            return len(self._data)


class ThreadSafeList:
    def __init__(self):
        self._data: List[Any] = []
        self._lock = threading.RLock()
        
    def append(self, item: Any):
        with self._lock:
            self._data.append(item)
            
    def extend(self, items: List[Any]):
        with self._lock:
            self._data.extend(items)
            
    def __getitem__(self, index: int) -> Any:
        with self._lock:
            return self._data[index]
            
    def __setitem__(self, index: int, value: Any):
        with self._lock:
            self._data[index] = value
            
    def __len__(self):
        with self._lock:
            return len(self._data)
            
    def __iter__(self):
        with self._lock:
            return iter(self._data.copy())
            
    def copy(self) -> List[Any]:
        with self._lock:
            return self._data.copy()


def get_thread_manager() -> ThreadSafeManager:
    return ThreadSafeManager()
