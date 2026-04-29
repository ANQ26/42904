from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from enum import Enum
import inspect


class ValidationError(Exception):
    def __init__(self, message: str, field: str = None, value: Any = None):
        self.message = message
        self.field = field
        self.value = value
        super().__init__(self._format_message())
        
    def _format_message(self) -> str:
        parts = [self.message]
        if self.field:
            parts.append(f' [Field: {self.field}]')
        if self.value is not None:
            parts.append(f' [Value: {self.value}]')
        return ''.join(parts)


class ErrorCode(Enum):
    INVALID_TYPE = 'invalid_type'
    OUT_OF_RANGE = 'out_of_range'
    REQUIRED_FIELD = 'required_field'
    INVALID_FORMAT = 'invalid_format'
    DUPLICATE_ENTRY = 'duplicate_entry'
    CONSTRAINT_VIOLATION = 'constraint_violation'
    INVALID_STATE = 'invalid_state'
    TOO_LONG = 'too_long'
    TOO_SHORT = 'too_short'


@dataclass
class ValidationResult:
    valid: bool
    errors: List[ValidationError]
    warnings: List[str]
    
    @property
    def error_count(self) -> int:
        return len(self.errors)
        
    @property
    def warning_count(self) -> int:
        return len(self.warnings)
        
    def raise_if_invalid(self):
        if not self.valid:
            if len(self.errors) == 1:
                raise self.errors[0]
            else:
                messages = '\n'.join(f'  - {e.message}' for e in self.errors)
                raise ValidationError(f'Multiple validation errors:\n{messages}')
                
    def add_error(self, message: str, field: str = None, value: Any = None):
        self.errors.append(ValidationError(message, field, value))
        self.valid = False
        
    def add_warning(self, message: str):
        self.warnings.append(message)


class DataValidator:
    def __init__(self, num_knowledge_points: int = 10, max_student_id: int = 10000):
        self.num_knowledge_points = num_knowledge_points
        self.max_student_id = max_student_id
        
    def validate_student_id(self, student_id: Any) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if student_id is None:
            result.add_error('Student ID is required', 'student_id', student_id)
            return result
            
        if not isinstance(student_id, (int, float)):
            result.add_error(f'Expected integer type, got {type(student_id).__name__}', 'student_id', student_id)
            return result
            
        if isinstance(student_id, float) and not student_id.is_integer():
            result.add_error('Student ID must be an integer', 'student_id', student_id)
            return result
            
        student_id = int(student_id)
        
        if student_id < 0:
            result.add_error('Student ID cannot be negative', 'student_id', student_id)
            
        if student_id > self.max_student_id:
            result.add_warning(f'Student ID {student_id} exceeds typical range')
            
        return result
        
    def validate_knowledge_point(self, kp: Any) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if kp is None:
            result.add_error('Knowledge point is required', 'knowledge_point', kp)
            return result
            
        if not isinstance(kp, (int, float)):
            result.add_error(f'Expected integer type, got {type(kp).__name__}', 'knowledge_point', kp)
            return result
            
        if isinstance(kp, float) and not kp.is_integer():
            result.add_error('Knowledge point must be an integer', 'knowledge_point', kp)
            return result
            
        kp = int(kp)
        
        if kp < 0:
            result.add_error('Knowledge point cannot be negative', 'knowledge_point', kp)
            
        if kp >= self.num_knowledge_points:
            result.add_error(
                f'Knowledge point {kp} is out of range (0 to {self.num_knowledge_points - 1})',
                'knowledge_point', kp
            )
            
        return result
        
    def validate_mastery_level(self, mastery: Any, field: str = 'mastery_level') -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if mastery is None:
            result.add_error(f'{field} is required', field, mastery)
            return result
            
        if not isinstance(mastery, (int, float)):
            result.add_error(f'Expected numeric type, got {type(mastery).__name__}', field, mastery)
            return result
            
        mastery = float(mastery)
        
        if mastery < 0.0 or mastery > 1.0:
            result.add_error(
                f'{field} must be between 0 and 1, got {mastery}',
                field, mastery
            )
            
        return result
        
    def validate_correct_flag(self, correct: Any) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if correct is None:
            result.add_error('Correct flag is required', 'correct', correct)
            return result
            
        if not isinstance(correct, (bool, int)):
            result.add_error(f'Expected boolean or integer, got {type(correct).__name__}', 'correct', correct)
            return result
            
        if isinstance(correct, int) and correct not in (0, 1):
            result.add_warning(f'Integer value {correct} will be treated as boolean')
            
        return result
        
    def validate_timestamp(self, timestamp: Any) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if timestamp is None:
            return result
            
        if not isinstance(timestamp, (int, float)):
            result.add_error(
                f'Expected numeric timestamp, got {type(timestamp).__name__}',
                'timestamp', timestamp
            )
            return result
            
        timestamp = float(timestamp)
        
        import time
        current_time = time.time()
        
        if timestamp < 0:
            result.add_error('Timestamp cannot be negative', 'timestamp', timestamp)
            
        if timestamp > current_time + 86400 * 365:
            result.add_warning('Timestamp is more than a year in the future')
            
        if timestamp < current_time - 86400 * 365 * 10:
            result.add_warning('Timestamp is more than 10 years in the past')
            
        return result
        
    def validate_difficulty(self, difficulty: Any) -> ValidationResult:
        result = self.validate_mastery_level(difficulty, 'difficulty')
        
        if result.valid:
            difficulty = float(difficulty)
            if difficulty < 0.2:
                result.add_warning(f'Difficulty {difficulty} is very low (below 0.2)')
            if difficulty > 0.8:
                result.add_warning(f'Difficulty {difficulty} is very high (above 0.8)')
                
        return result
        
    def validate_exercise_id(self, exercise_id: Any) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if exercise_id is None:
            return result
            
        if not isinstance(exercise_id, (int, float)):
            result.add_error(
                f'Expected integer exercise ID, got {type(exercise_id).__name__}',
                'exercise_id', exercise_id
            )
            return result
            
        if isinstance(exercise_id, float) and not exercise_id.is_integer():
            result.add_error('Exercise ID must be an integer', 'exercise_id', exercise_id)
            return result
            
        exercise_id = int(exercise_id)
        
        if exercise_id < 0:
            result.add_error('Exercise ID cannot be negative', 'exercise_id', exercise_id)
            
        return result
        
    def validate_interaction(
        self,
        interaction: Dict[str, Any]
    ) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if not isinstance(interaction, dict):
            result.add_error(
                f'Expected dictionary, got {type(interaction).__name__}',
                'interaction', interaction
            )
            return result
            
        required_fields = ['knowledge_point', 'correct']
        for field in required_fields:
            if field not in interaction:
                result.add_error(f'Missing required field: {field}', field)
                
        if not result.valid:
            return result
            
        kp_result = self.validate_knowledge_point(interaction.get('knowledge_point'))
        if not kp_result.valid:
            result.errors.extend(kp_result.errors)
            result.valid = False
        result.warnings.extend(kp_result.warnings)
        
        correct_result = self.validate_correct_flag(interaction.get('correct'))
        if not correct_result.valid:
            result.errors.extend(correct_result.errors)
            result.valid = False
        result.warnings.extend(correct_result.warnings)
        
        if 'timestamp' in interaction:
            ts_result = self.validate_timestamp(interaction.get('timestamp'))
            if not ts_result.valid:
                result.errors.extend(ts_result.errors)
                result.valid = False
            result.warnings.extend(ts_result.warnings)
            
        if 'item_difficulty' in interaction:
            diff_result = self.validate_difficulty(interaction.get('item_difficulty'))
            if not diff_result.valid:
                result.errors.extend(diff_result.errors)
                result.valid = False
            result.warnings.extend(diff_result.warnings)
            
        if 'exercise_id' in interaction:
            ex_result = self.validate_exercise_id(interaction.get('exercise_id'))
            if not ex_result.valid:
                result.errors.extend(ex_result.errors)
                result.valid = False
            result.warnings.extend(ex_result.warnings)
            
        return result
        
    def validate_initial_mastery(
        self,
        initial_mastery: Any,
        expected_length: int = None
    ) -> ValidationResult:
        result = ValidationResult(valid=True, errors=[], warnings=[])
        
        if initial_mastery is None:
            return result
            
        expected_length = expected_length or self.num_knowledge_points
        
        try:
            import numpy as np
            if isinstance(initial_mastery, np.ndarray):
                mastery_list = initial_mastery.tolist()
            else:
                mastery_list = list(initial_mastery)
        except (TypeError, ValueError) as e:
            result.add_error(
                f'Failed to convert initial_mastery to list: {e}',
                'initial_mastery', initial_mastery
            )
            return result
            
        if len(mastery_list) != expected_length:
            result.add_error(
                f'Expected {expected_length} mastery values, got {len(mastery_list)}',
                'initial_mastery', len(mastery_list)
            )
            result.valid = False
            
        for i, value in enumerate(mastery_list):
            mastery_result = self.validate_mastery_level(value, f'mastery[{i}]')
            if not mastery_result.valid:
                result.errors.extend(mastery_result.errors)
                result.valid = False
            result.warnings.extend(mastery_result.warnings)
            
        return result
        
    def validate_and_clean_interaction(
        self,
        interaction: Dict[str, Any]
    ) -> Tuple[bool, Dict, ValidationResult]:
        result = self.validate_interaction(interaction)
        
        if not result.valid:
            return False, {}, result
            
        cleaned = {}
        
        kp = interaction['knowledge_point']
        if isinstance(kp, float):
            kp = int(kp)
        cleaned['knowledge_point'] = kp
        
        correct = interaction['correct']
        if isinstance(correct, int):
            correct = bool(correct)
        cleaned['correct'] = correct
        
        import time
        timestamp = interaction.get('timestamp', time.time())
        if isinstance(timestamp, int):
            timestamp = float(timestamp)
        cleaned['timestamp'] = timestamp
        
        if 'exercise_id' in interaction:
            ex_id = interaction['exercise_id']
            if isinstance(ex_id, float):
                ex_id = int(ex_id)
            cleaned['exercise_id'] = ex_id
            
        if 'item_difficulty' in interaction:
            cleaned['item_difficulty'] = float(interaction['item_difficulty'])
            
        if 'response_time_seconds' in interaction:
            rt = interaction['response_time_seconds']
            if rt is not None:
                cleaned['response_time_seconds'] = float(rt)
                
        if 'metadata' in interaction:
            cleaned['metadata'] = interaction['metadata']
            
        return True, cleaned, result


def get_validator(num_knowledge_points: int = 10) -> DataValidator:
    return DataValidator(num_knowledge_points=num_knowledge_points)
