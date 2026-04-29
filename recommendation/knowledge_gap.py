import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class KnowledgeGap:
    kp_id: int
    mastery_level: float
    expected_mastery: float
    gap_size: float
    criticality: str
    impact_analysis: Dict[str, Any]
    recommendations: List[str]


@dataclass
class GapAnalysisResult:
    gaps: List[KnowledgeGap]
    overall_mastery: float
    critical_gap_count: int
    improvement_potential: float
    remediation_plan: Dict[str, Any]


class KnowledgeGapDetector:
    def __init__(
        self,
        num_knowledge_points: int,
        mastery_threshold: float = 0.7,
        critical_threshold: float = 0.4
    ):
        self.num_knowledge_points = num_knowledge_points
        self.mastery_threshold = mastery_threshold
        self.critical_threshold = critical_threshold
        
        self.prerequisite_graph = self._build_default_prerequisites()
        self.kp_importance = self._build_default_importance()
        
    def _build_default_prerequisites(self) -> Dict[int, List[int]]:
        prerequisites = {}
        for i in range(self.num_knowledge_points):
            if i > 0:
                prerequisites[i] = [i - 1]
            else:
                prerequisites[i] = []
        return prerequisites
    
    def _build_default_importance(self) -> Dict[int, float]:
        importance = {}
        for i in range(self.num_knowledge_points):
            dependents = sum(
                1 for kp, prereqs in self.prerequisite_graph.items()
                if i in prereqs
            )
            importance[i] = 1.0 + min(dependents * 0.2, 1.0)
        return importance
    
    def detect_gaps(
        self,
        current_mastery: np.ndarray,
        expected_mastery: Optional[np.ndarray] = None,
        student_history: Optional[List[Dict]] = None
    ) -> GapAnalysisResult:
        if expected_mastery is None:
            expected_mastery = np.ones(self.num_knowledge_points) * self.mastery_threshold
            
        gaps = []
        critical_count = 0
        
        for kp_id in range(self.num_knowledge_points):
            mastery = current_mastery[kp_id] if kp_id < len(current_mastery) else 0.0
            expected = expected_mastery[kp_id] if kp_id < len(expected_mastery) else self.mastery_threshold
            
            gap_size = max(0, expected - mastery)
            
            if gap_size > 0:
                criticality = self._determine_criticality(
                    mastery,
                    expected,
                    kp_id
                )
                
                if criticality == 'critical':
                    critical_count += 1
                    
                impact_analysis = self._analyze_gap_impact(
                    kp_id,
                    mastery,
                    expected
                )
                
                recommendations = self._generate_recommendations(
                    kp_id,
                    mastery,
                    gap_size,
                    criticality,
                    student_history
                )
                
                gaps.append(KnowledgeGap(
                    kp_id=kp_id,
                    mastery_level=mastery,
                    expected_mastery=expected,
                    gap_size=gap_size,
                    criticality=criticality,
                    impact_analysis=impact_analysis,
                    recommendations=recommendations
                ))
                
        gaps.sort(key=lambda x: (
            0 if x.criticality == 'critical' else 1 if x.criticality == 'high' else 2,
            -x.gap_size
        ))
        
        overall_mastery = np.mean(current_mastery) if len(current_mastery) > 0 else 0.0
        
        improvement_potential = sum(g.gap_size for g in gaps) / len(gaps) if gaps else 0.0
        
        remediation_plan = self._generate_remediation_plan(gaps, current_mastery)
        
        return GapAnalysisResult(
            gaps=gaps,
            overall_mastery=overall_mastery,
            critical_gap_count=critical_count,
            improvement_potential=improvement_potential,
            remediation_plan=remediation_plan
        )
    
    def _determine_criticality(
        self,
        mastery: float,
        expected: float,
        kp_id: int
    ) -> str:
        importance = self.kp_importance.get(kp_id, 1.0)
        gap_ratio = (expected - mastery) / max(expected, 0.1)
        
        if mastery < self.critical_threshold or (gap_ratio > 0.5 and importance >= 1.5):
            return 'critical'
        elif mastery < self.mastery_threshold * 0.8 or gap_ratio > 0.3:
            return 'high'
        elif mastery < self.mastery_threshold:
            return 'medium'
        else:
            return 'low'
    
    def _analyze_gap_impact(
        self,
        kp_id: int,
        mastery: float,
        expected: float
    ) -> Dict[str, Any]:
        dependents = []
        for dep_kp, prereqs in self.prerequisite_graph.items():
            if kp_id in prereqs:
                dependents.append(dep_kp)
                
        impact = {
            'dependent_knowledge_points': dependents,
            'num_dependents': len(dependents),
            'importance_score': self.kp_importance.get(kp_id, 1.0),
            'prerequisites': self.prerequisite_graph.get(kp_id, []),
            'gap_percentage': (expected - mastery) / max(expected, 0.01) * 100
        }
        
        if dependents:
            impact['blocked_knowledge'] = True
            impact['potential_chain_effect'] = len(dependents) > 2
        else:
            impact['blocked_knowledge'] = False
            impact['potential_chain_effect'] = False
            
        return impact
    
    def _generate_recommendations(
        self,
        kp_id: int,
        mastery: float,
        gap_size: float,
        criticality: str,
        student_history: Optional[List[Dict]]
    ) -> List[str]:
        recommendations = []
        
        prerequisites = self.prerequisite_graph.get(kp_id, [])
        if prerequisites:
            recommendations.append(f"先复习前置知识点：{', '.join(map(str, prerequisites))}")
            
        if criticality == 'critical':
            recommendations.append("需要立即加强学习，此知识点是其他内容的基础")
            recommendations.append("建议完成基础习题集后再进行进阶练习")
        elif criticality == 'high':
            recommendations.append("建议优先学习此知识点")
            recommendations.append("可以适当增加练习量")
        else:
            recommendations.append("建议进行针对性复习")
            
        if student_history:
            kp_history = [
                h for h in student_history
                if h.get('knowledge_point') == kp_id
            ]
            if kp_history:
                recent_accuracy = sum(
                    1 for h in kp_history[-5:]
                    if h.get('correct', False)
                ) / min(5, len(kp_history[-5:]))
                
                if recent_accuracy < 0.5:
                    recommendations.append("近期练习准确率较低，建议从基础概念重新学习")
                elif recent_accuracy < 0.7:
                    recommendations.append("建议增加中难度练习以巩固理解")
                    
        return recommendations
    
    def _generate_remediation_plan(
        self,
        gaps: List[KnowledgeGap],
        current_mastery: np.ndarray
    ) -> Dict[str, Any]:
        if not gaps:
            return {
                'status': 'no_gaps',
                'message': '所有知识点已达到预期掌握程度'
            }
            
        critical_gaps = [g for g in gaps if g.criticality == 'critical']
        high_gaps = [g for g in gaps if g.criticality == 'high']
        medium_gaps = [g for g in gaps if g.criticality == 'medium']
        
        learning_order = []
        
        for gap in critical_gaps + high_gaps + medium_gaps:
            prereqs = self.prerequisite_graph.get(gap.kp_id, [])
            for prereq in prereqs:
                if prereq not in [item['kp_id'] for item in learning_order]:
                    learning_order.append({
                        'kp_id': prereq,
                        'type': 'prerequisite_review',
                        'estimated_time': 20.0
                    })
                    
            if gap.kp_id not in [item['kp_id'] for item in learning_order]:
                learning_order.append({
                    'kp_id': gap.kp_id,
                    'type': 'target_learning',
                    'criticality': gap.criticality,
                    'gap_size': gap.gap_size,
                    'estimated_time': 30.0 + gap.gap_size * 30.0
                })
                
        total_estimated_time = sum(item.get('estimated_time', 30.0) for item in learning_order)
        
        milestones = []
        if critical_gaps:
            milestones.append({
                'milestone': '解决关键知识缺口',
                'kp_ids': [g.kp_id for g in critical_gaps],
                'target_mastery': self.mastery_threshold * 0.6
            })
            
        if high_gaps:
            milestones.append({
                'milestone': '巩固重要知识点',
                'kp_ids': [g.kp_id for g in high_gaps],
                'target_mastery': self.mastery_threshold * 0.8
            })
            
        milestones.append({
            'milestone': '达到整体目标',
            'kp_ids': [g.kp_id for g in gaps],
            'target_mastery': self.mastery_threshold
        })
        
        return {
            'status': 'remediation_needed',
            'learning_order': learning_order,
            'total_estimated_time_minutes': total_estimated_time,
            'milestones': milestones,
            'gap_summary': {
                'critical': len(critical_gaps),
                'high': len(high_gaps),
                'medium': len(medium_gaps),
                'total': len(gaps)
            }
        }
    
    def analyze_prerequisite_chain(
        self,
        target_kp: int,
        current_mastery: np.ndarray
    ) -> Dict[str, Any]:
        chain = []
        stack = [target_kp]
        visited = set()
        
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            
            prereqs = self.prerequisite_graph.get(current, [])
            mastery = current_mastery[current] if current < len(current_mastery) else 0.0
            
            chain.append({
                'kp_id': current,
                'mastery': mastery,
                'prerequisites': prereqs,
                'needs_attention': mastery < self.mastery_threshold
            })
            
            for prereq in prereqs:
                if prereq not in visited:
                    stack.append(prereq)
                    
        chain.reverse()
        
        blocked_nodes = []
        for node in chain:
            if node['needs_attention']:
                for prereq in node['prerequisites']:
                    prereq_mastery = current_mastery[prereq] if prereq < len(current_mastery) else 0.0
                    if prereq_mastery < self.mastery_threshold * 0.6:
                        blocked_nodes.append({
                            'blocked_kp': node['kp_id'],
                            'blocking_kp': prereq,
                            'blocking_mastery': prereq_mastery,
                            'reason': '前置知识点掌握不足'
                        })
                        
        return {
            'prerequisite_chain': chain,
            'chain_length': len(chain),
            'blocked_nodes': blocked_nodes,
            'can_learn_target': len(blocked_nodes) == 0 and current_mastery[target_kp] < self.mastery_threshold
        }
