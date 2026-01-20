from src.ZX.zx_and_data_v2 import AnnotatedZX
from typing import Callable, Any, Optional, Union
from src.core.gate import IBM_GATESET
import pyzx as zx
from pyzx.graph.base import BaseGraph, VT,ET
from pyzx.utils import EdgeType, VertexType
from pyzx.simplify import interior_clifford_simp, pivot_gadget_simp,clifford_simp,gadget_simp
#from src.core.transpiler import Transpiler

class Transpiler:

    def __init__(self, g:AnnotatedZX):
        self.g = g
        self.base = IBM_GATESET

    @staticmethod
    def rule_default(anng:AnnotatedZX,n:int):
        """renvoie une liste contenant les n sommets de plus grand degré"""
        assert n <= len(anng.g.vertices()), "n supérieur au nombre de sommets du graphe !"
        vertices = list(anng.g.vertices())
        vertices.sort(key=lambda v: anng.g.vertex_degree(v), reverse=True)
        return vertices[:n]

## FULL REDUCE A MODIFIER ET OVERRIDE POUR INCORPORER LES MODIFS DE LABELS !    

    def full_reduce(self, *,quiet:bool=True, stats:Optional[Any]=None) -> None:
        self.g.full_reduce_hooked()


    def optimize_subgraph(self,rule:Optional[Callable[[Any],Any]]):
        if rule == None:
            rule = Transpiler.rule_default
        subgraph : AnnotatedZX = self.g.extract_subgraph(rule(self.g))
        pass # A COMPLETER

