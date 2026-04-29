import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass
from collections import defaultdict, Counter
from itertools import combinations
import math


@dataclass
class Pattern:
    items: Tuple
    support: float
    confidence: Optional[float] = None
    lift: Optional[float] = None
    
    def __hash__(self):
        return hash(self.items)
    
    def __eq__(self, other):
        return self.items == other.items


class PatternMiner:
    def __init__(
        self,
        min_support: float = 0.1,
        min_confidence: float = 0.5,
        max_pattern_length: int = 5
    ):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_pattern_length = max_pattern_length
        
    def apriori(self, transactions: List[List]) -> List[Pattern]:
        if not transactions:
            return []
            
        item_counts = Counter()
        for transaction in transactions:
            for item in transaction:
                item_counts[item] += 1
                
        n_transactions = len(transactions)
        
        frequent_items = []
        for item, count in item_counts.items():
            support = count / n_transactions
            if support >= self.min_support:
                frequent_items.append(
                    Pattern(items=(item,), support=support)
                )
                
        all_patterns = frequent_items.copy()
        current_patterns = {(p.items): p.support for p in frequent_items}
        
        for k in range(2, self.max_pattern_length + 1):
            candidate_itemsets = self._generate_candidates(current_patterns, k)
            
            if not candidate_itemsets:
                break
                
            candidate_counts = defaultdict(int)
            for transaction in transactions:
                transaction_set = set(transaction)
                for candidate in candidate_itemsets:
                    if set(candidate).issubset(transaction_set):
                        candidate_counts[candidate] += 1
                        
            new_patterns = {}
            for candidate, count in candidate_counts.items():
                support = count / n_transactions
                if support >= self.min_support:
                    new_patterns[candidate] = support
                    all_patterns.append(
                        Pattern(items=candidate, support=support)
                    )
                    
            if not new_patterns:
                break
                
            current_patterns = new_patterns
            
        return all_patterns
    
    def _generate_candidates(
        self,
        frequent_itemsets: Dict[Tuple, float],
        k: int
    ) -> List[Tuple]:
        candidates = set()
        items_list = list(frequent_itemsets.keys())
        
        for i in range(len(items_list)):
            for j in range(i + 1, len(items_list)):
                set1 = set(items_list[i])
                set2 = set(items_list[j])
                
                union = set1.union(set2)
                if len(union) == k:
                    candidates.add(tuple(sorted(union)))
                    
        return list(candidates)
    
    def generate_association_rules(
        self,
        patterns: List[Pattern],
        transactions: List[List]
    ) -> List[Dict]:
        rules = []
        
        itemset_support = {p.items: p.support for p in patterns}
        
        for pattern in patterns:
            if len(pattern.items) < 2:
                continue
                
            for r in range(1, len(pattern.items)):
                for antecedent in combinations(pattern.items, r):
                    antecedent = tuple(sorted(antecedent))
                    consequent = tuple(
                        sorted(set(pattern.items) - set(antecedent))
                    )
                    
                    if antecedent in itemset_support:
                        confidence = pattern.support / itemset_support[antecedent]
                        
                        if confidence >= self.min_confidence:
                            consequent_support = itemset_support.get(consequent, 0)
                            lift = (
                                confidence / consequent_support
                                if consequent_support > 0 else float('inf')
                            )
                            
                            rules.append({
                                'antecedent': antecedent,
                                'consequent': consequent,
                                'support': pattern.support,
                                'confidence': confidence,
                                'lift': lift
                            })
                            
        return sorted(rules, key=lambda x: x['lift'], reverse=True)


class LearningBehaviorAnalyzer:
    def __init__(
        self,
        num_knowledge_points: int,
        time_window_hours: float = 24.0
    ):
        self.num_knowledge_points = num_knowledge_points
        self.time_window_hours = time_window_hours
        self.pattern_miner = PatternMiner()
        
    def extract_learning_sequences(
        self,
        interactions: List[Dict]
    ) -> List[List[Tuple]]:
        if not interactions:
            return []
            
        sorted_interactions = sorted(interactions, key=lambda x: x.get('timestamp', 0))
        
        sequences = []
        current_sequence = []
        prev_timestamp = None
        
        for interaction in sorted_interactions:
            timestamp = interaction.get('timestamp', 0)
            kp = interaction.get('knowledge_point', 0)
            correct = interaction.get('correct', False)
            action_type = interaction.get('action_type', 'practice')
            
            if prev_timestamp is not None:
                time_diff = (timestamp - prev_timestamp) / 3600.0
                if time_diff > self.time_window_hours and current_sequence:
                    sequences.append(current_sequence)
                    current_sequence = []
                    
            item = (kp, int(correct), action_type)
            current_sequence.append(item)
            prev_timestamp = timestamp
            
        if current_sequence:
            sequences.append(current_sequence)
            
        return sequences
    
    def mine_learning_patterns(
        self,
        sequences: List[List[Tuple]]
    ) -> Dict:
        transactions = []
        for seq in sequences:
            transaction = []
            for item in seq:
                kp, correct, action_type = item
                if correct:
                    transaction.append(f"kp_{kp}_correct")
                else:
                    transaction.append(f"kp_{kp}_incorrect")
                transaction.append(f"action_{action_type}")
            transactions.append(transaction)
            
        patterns = self.pattern_miner.apriori(transactions)
        rules = self.pattern_miner.generate_association_rules(patterns, transactions)
        
        return {
            'patterns': [
                {'items': p.items, 'support': p.support}
                for p in patterns
            ],
            'rules': rules,
            'num_transactions': len(transactions)
        }
    
    def analyze_learning_trajectory(
        self,
        history: List[Dict]
    ) -> Dict:
        if not history:
            return {'message': 'No learning history available'}
            
        sorted_history = sorted(history, key=lambda x: x.get('timestamp', 0))
        
        kp_progress = defaultdict(lambda: {'attempts': 0, 'correct': 0, 'timestamps': []})
        
        for interaction in sorted_history:
            kp = interaction.get('knowledge_point', 0)
            correct = interaction.get('correct', False)
            timestamp = interaction.get('timestamp', 0)
            
            kp_progress[kp]['attempts'] += 1
            if correct:
                kp_progress[kp]['correct'] += 1
            kp_progress[kp]['timestamps'].append(timestamp)
            
        mastery_scores = {}
        for kp, stats in kp_progress.items():
            if stats['attempts'] > 0:
                mastery_scores[kp] = stats['correct'] / stats['attempts']
            else:
                mastery_scores[kp] = 0.0
                
        transition_matrix = np.zeros((self.num_knowledge_points, self.num_knowledge_points))
        
        for i in range(len(sorted_history) - 1):
            current_kp = sorted_history[i].get('knowledge_point', 0)
            next_kp = sorted_history[i + 1].get('knowledge_point', 0)
            transition_matrix[current_kp, next_kp] += 1
            
        row_sums = transition_matrix.sum(axis=1, keepdims=True)
        transition_matrix = np.divide(
            transition_matrix, 
            row_sums, 
            out=np.zeros_like(transition_matrix), 
            where=row_sums != 0
        )
        
        time_intervals = []
        for i in range(len(sorted_history) - 1):
            t1 = sorted_history[i].get('timestamp', 0)
            t2 = sorted_history[i + 1].get('timestamp', 0)
            time_intervals.append((t2 - t1) / 60.0)
            
        avg_interval = np.mean(time_intervals) if time_intervals else 0
        
        return {
            'mastery_scores': mastery_scores,
            'transition_matrix': transition_matrix.tolist(),
            'total_interactions': len(sorted_history),
            'unique_knowledge_points': len(kp_progress),
            'avg_time_interval_minutes': avg_interval,
            'kp_statistics': {
                kp: {
                    'attempts': stats['attempts'],
                    'correct': stats['correct'],
                    'accuracy': stats['correct'] / stats['attempts'] if stats['attempts'] > 0 else 0
                }
                for kp, stats in kp_progress.items()
            }
        }
    
    def detect_learning_anomalies(
        self,
        history: List[Dict],
        threshold_std: float = 2.0
    ) -> List[Dict]:
        if len(history) < 5:
            return []
            
        sorted_history = sorted(history, key=lambda x: x.get('timestamp', 0))
        
        correct_sequence = [1 if h.get('correct', False) else 0 for h in sorted_history]
        
        window_size = 5
        anomalies = []
        
        for i in range(window_size, len(sorted_history)):
            window = correct_sequence[i - window_size:i]
            current = correct_sequence[i]
            
            window_mean = np.mean(window)
            window_std = np.std(window) + 1e-6
            
            if abs(current - window_mean) > threshold_std * window_std:
                anomalies.append({
                    'index': i,
                    'timestamp': sorted_history[i].get('timestamp'),
                    'knowledge_point': sorted_history[i].get('knowledge_point'),
                    'expected': window_mean,
                    'actual': current,
                    'type': 'sudden_drop' if current < window_mean else 'sudden_improvement'
                })
                
        return anomalies
    
    def calculate_learning_rate(
        self,
        history: List[Dict],
        kp: int
    ) -> float:
        kp_history = [
            h for h in history 
            if h.get('knowledge_point', 0) == kp
        ]
        
        if len(kp_history) < 2:
            return 0.0
            
        sorted_kp = sorted(kp_history, key=lambda x: x.get('timestamp', 0))
        
        half_window = len(sorted_kp) // 2
        
        first_half = sorted_kp[:half_window]
        second_half = sorted_kp[half_window:]
        
        first_acc = sum(1 for h in first_half if h.get('correct', False)) / len(first_half)
        second_acc = sum(1 for h in second_half if h.get('correct', False)) / len(second_half)
        
        return second_acc - first_acc
