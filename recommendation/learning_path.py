import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict, deque
import heapq


@dataclass
class PathNode:
    kp_id: int
    name: str = ""
    mastery_level: float = 0.0
    difficulty: float = 0.5
    prerequisites: List[int] = field(default_factory=list)
    dependencies: List[int] = field(default_factory=list)
    estimated_time: float = 30.0
    importance: float = 1.0
    
    def __lt__(self, other):
        return self.kp_id < other.kp_id


@dataclass
class LearningPath:
    path: List[PathNode]
    total_estimated_time: float
    mastery_goal: float
    confidence: float
    metadata: Dict = field(default_factory=dict)


class KnowledgeGraph:
    def __init__(self, num_knowledge_points: int):
        self.num_knowledge_points = num_knowledge_points
        self.nodes: Dict[int, PathNode] = {}
        self.adjacency: Dict[int, List[int]] = defaultdict(list)
        self.reverse_adjacency: Dict[int, List[int]] = defaultdict(list)
        
        for kp_id in range(num_knowledge_points):
            self.nodes[kp_id] = PathNode(
                kp_id=kp_id,
                name=f"知识点_{kp_id}",
                prerequisites=[kp_id - 1] if kp_id > 0 else [],
                dependencies=[]
            )
            if kp_id > 0:
                self.adjacency[kp_id - 1].append(kp_id)
                self.reverse_adjacency[kp_id].append(kp_id - 1)
                
    def add_prerequisite(self, kp_id: int, prerequisite_id: int):
        if kp_id not in self.nodes:
            self.nodes[kp_id] = PathNode(kp_id=kp_id)
            
        if prerequisite_id not in self.nodes[kp_id].prerequisites:
            self.nodes[kp_id].prerequisites.append(prerequisite_id)
            self.adjacency[prerequisite_id].append(kp_id)
            self.reverse_adjacency[kp_id].append(prerequisite_id)
            
    def get_node(self, kp_id: int) -> Optional[PathNode]:
        return self.nodes.get(kp_id)
    
    def get_prerequisites(self, kp_id: int) -> List[int]:
        node = self.get_node(kp_id)
        return node.prerequisites if node else []
    
    def get_dependents(self, kp_id: int) -> List[int]:
        return self.adjacency.get(kp_id, [])
    
    def topological_sort(self) -> List[int]:
        in_degree = {kp_id: len(node.prerequisites) for kp_id, node in self.nodes.items()}
        
        queue = deque([kp_id for kp_id, degree in in_degree.items() if degree == 0])
        result = []
        
        while queue:
            current = queue.popleft()
            result.append(current)
            
            for neighbor in self.adjacency.get(current, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
                    
        return result
    
    def get_subgraph(self, target_kps: List[int]) -> 'KnowledgeGraph':
        all_kps = set()
        
        for kp in target_kps:
            stack = [kp]
            while stack:
                current = stack.pop()
                if current in all_kps:
                    continue
                all_kps.add(current)
                stack.extend(self.get_prerequisites(current))
                
        subgraph = KnowledgeGraph(0)
        subgraph.num_knowledge_points = len(all_kps)
        
        for kp in all_kps:
            if kp in self.nodes:
                subgraph.nodes[kp] = self.nodes[kp]
                
        for kp in all_kps:
            for neighbor in self.adjacency.get(kp, []):
                if neighbor in all_kps:
                    subgraph.adjacency[kp].append(neighbor)
                    subgraph.reverse_adjacency[neighbor].append(kp)
                    
        return subgraph


class LearningPathPlanner:
    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        mastery_threshold: float = 0.7,
        max_path_length: int = 20
    ):
        self.knowledge_graph = knowledge_graph
        self.mastery_threshold = mastery_threshold
        self.max_path_length = max_path_length
        
    def plan_learning_path(
        self,
        current_mastery: np.ndarray,
        target_kp: int,
        time_budget_minutes: Optional[float] = None
    ) -> LearningPath:
        target_node = self.knowledge_graph.get_node(target_kp)
        if not target_node:
            return LearningPath(
                path=[],
                total_estimated_time=0.0,
                mastery_goal=0.0,
                confidence=0.0
            )
            
        required_prerequisites = self._collect_all_prerequisites(target_kp)
        
        learning_order = self._determine_learning_order(
            required_prerequisites + [target_kp],
            current_mastery
        )
        
        path_nodes = []
        total_time = 0.0
        
        for kp_id in learning_order:
            node = self.knowledge_graph.get_node(kp_id)
            if node:
                if current_mastery[kp_id] < self.mastery_threshold:
                    node_copy = PathNode(
                        kp_id=node.kp_id,
                        name=node.name,
                        mastery_level=current_mastery[kp_id],
                        difficulty=node.difficulty,
                        prerequisites=node.prerequisites.copy(),
                        dependencies=node.dependencies.copy(),
                        estimated_time=node.estimated_time,
                        importance=node.importance
                    )
                    path_nodes.append(node_copy)
                    total_time += node.estimated_time
                    
        if target_kp not in [n.kp_id for n in path_nodes]:
            if current_mastery[target_kp] >= self.mastery_threshold:
                node = self.knowledge_graph.get_node(target_kp)
                if node:
                    path_nodes.append(node)
                    
        confidence = self._calculate_path_confidence(path_nodes, current_mastery)
        
        return LearningPath(
            path=path_nodes,
            total_estimated_time=total_time,
            mastery_goal=self.mastery_threshold,
            confidence=confidence,
            metadata={
                'target_kp': target_kp,
                'num_prerequisites': len(required_prerequisites),
                'time_budget_used': time_budget_minutes
            }
        )
    
    def _collect_all_prerequisites(self, target_kp: int) -> List[int]:
        prerequisites = set()
        stack = [target_kp]
        
        while stack:
            current = stack.pop()
            node_prereqs = self.knowledge_graph.get_prerequisites(current)
            
            for prereq in node_prereqs:
                if prereq not in prerequisites:
                    prerequisites.add(prereq)
                    stack.append(prereq)
                    
        return list(prerequisites)
    
    def _determine_learning_order(
        self,
        kps_to_learn: List[int],
        current_mastery: np.ndarray
    ) -> List[int]:
        subgraph = self.knowledge_graph.get_subgraph(kps_to_learn)
        
        topological_order = subgraph.topological_sort()
        
        learning_order = []
        for kp in topological_order:
            if kp in kps_to_learn:
                learning_order.append(kp)
                
        return learning_order
    
    def _calculate_path_confidence(
        self,
        path_nodes: List[PathNode],
        current_mastery: np.ndarray
    ) -> float:
        if not path_nodes:
            return 1.0
            
        total_importance = sum(node.importance for node in path_nodes)
        if total_importance == 0:
            return 0.5
            
        weighted_confidence = 0.0
        for node in path_nodes:
            mastery_contribution = current_mastery[node.kp_id]
            weight = node.importance / total_importance
            weighted_confidence += mastery_contribution * weight
            
        return weighted_confidence
    
    def plan_multiple_targets(
        self,
        current_mastery: np.ndarray,
        target_kps: List[int],
        time_budget_minutes: Optional[float] = None
    ) -> List[LearningPath]:
        prioritized_targets = self._prioritize_targets(
            target_kps,
            current_mastery
        )
        
        paths = []
        remaining_time = time_budget_minutes
        
        for target_kp in prioritized_targets:
            if remaining_time is not None and remaining_time <= 0:
                break
                
            path = self.plan_learning_path(
                current_mastery,
                target_kp,
                remaining_time
            )
            
            if path.path:
                paths.append(path)
                if remaining_time is not None:
                    remaining_time -= path.total_estimated_time
                    
        return paths
    
    def _prioritize_targets(
        self,
        target_kps: List[int],
        current_mastery: np.ndarray
    ) -> List[int]:
        scored_kps = []
        
        for kp in target_kps:
            mastery = current_mastery[kp] if kp < len(current_mastery) else 0.0
            
            node = self.knowledge_graph.get_node(kp)
            importance = node.importance if node else 1.0
            
            dependents = self.knowledge_graph.get_dependents(kp)
            dependent_count = len(dependents)
            
            score = (
                (1 - mastery) * 0.4 +
                importance * 0.3 +
                min(dependent_count * 0.1, 0.3)
            )
            
            scored_kps.append((kp, score))
            
        scored_kps.sort(key=lambda x: x[1], reverse=True)
        
        return [kp for kp, _ in scored_kps]
    
    def recommend_next_step(
        self,
        current_mastery: np.ndarray,
        recent_interactions: List[Dict]
    ) -> Dict:
        weak_points = []
        for kp_id, mastery in enumerate(current_mastery):
            if mastery < self.mastery_threshold:
                weak_points.append({
                    'kp_id': kp_id,
                    'mastery': mastery,
                    'gap': self.mastery_threshold - mastery
                })
                
        if not weak_points:
            return {
                'recommended_action': 'review_mastered',
                'message': '所有知识点已掌握，建议进行综合复习'
            }
            
        weak_points.sort(key=lambda x: x['gap'], reverse=True)
        
        for candidate in weak_points:
            kp_id = candidate['kp_id']
            prerequisites = self.knowledge_graph.get_prerequisites(kp_id)
            
            prereqs_met = all(
                current_mastery[p] >= self.mastery_threshold * 0.6
                for p in prerequisites
            )
            
            if prereqs_met or not prerequisites:
                node = self.knowledge_graph.get_node(kp_id)
                return {
                    'recommended_action': 'learn',
                    'knowledge_point': kp_id,
                    'mastery_level': candidate['mastery'],
                    'target_mastery': self.mastery_threshold,
                    'estimated_time_minutes': node.estimated_time if node else 30.0,
                    'prerequisites_met': prereqs_met,
                    'message': f'建议学习知识点 {kp_id}，当前掌握程度 {candidate["mastery"]:.1%}'
                }
                
        prereq_kp = weak_points[-1]['kp_id']
        prereqs = self.knowledge_graph.get_prerequisites(prereq_kp)
        for p in prereqs:
            if current_mastery[p] < self.mastery_threshold * 0.6:
                node = self.knowledge_graph.get_node(p)
                return {
                    'recommended_action': 'review_prerequisite',
                    'knowledge_point': p,
                    'mastery_level': current_mastery[p],
                    'target_mastery': self.mastery_threshold * 0.6,
                    'estimated_time_minutes': node.estimated_time if node else 20.0,
                    'message': f'需要先复习前置知识点 {p}，才能继续学习后续内容'
                }
                
        return {
            'recommended_action': 'start_from_beginning',
            'knowledge_point': 0,
            'message': '建议从基础知识点开始系统学习'
        }
