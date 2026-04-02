from src.core.operation import OpList
from src.core.circuit import Circuit, Op, Gate, SWAP
from src.utils.linked_list import LinkedList, Node
from abc import ABC, abstractmethod
from typing import Iterable, Self, Type, Callable
import logging

logger = logging.getLogger(__name__)


class ParallelOp:
    """Classe pour représenter une opération parallèle sur des qubits. Utilisée pour `ParallelCircuit`."""

    _count = 0

    def __init__(self, gate: Gate) -> None:
        self.gate: Gate = gate
        self.first: bool = False
        # Indice du fil par rapport à ``op.qubits`` (0..NQUBITS-1) pour recoller les lignes
        # self.wire_ix: int = 0
        self.id:int = ParallelOp._count
        ParallelOp._count += 1
    
    @staticmethod
    def from_gate(gate: Gate) -> list['ParallelOp']:
        if gate.NQUBITS == 1:
            return [ParallelOp(gate)]
        elif gate.NQUBITS == 2:
            p1 = ParallelOp(gate)
            ParallelOp._count -= 1
            p2 = ParallelOp(gate)
            p1.first = True
            p2.first = False
            # p1.wire_ix = 0
            # p2.wire_ix = 1
            return [p1, p2]
        # elif gate.NQUBITS == 3:              # les portes à 3 qubits ne sont pas considérées ici mais au cas où on voudrait changer ça plus tard
        #     p1 = ParallelOp(gate)
        #     ParallelOp._count -= 1
        #     p2 = ParallelOp(gate)
        #     ParallelOp._count -= 1
        #     p3 = ParallelOp(gate)
        #     p1.first = True
        #     p2.first = False
        #     p3.first = False
        #     p1.wire_ix = 0
        #     p2.wire_ix = 1
        #     p3.wire_ix = 2
        #     return [p1, p2, p3]
        else:
            raise ValueError(f"Gate {gate} not supported")
        
    def __repr__(self) -> str:
        return f"[{self.gate} {'X' if self.first else ''} ({self.id})]"


class DummyGate(Gate):
    """
    Classe pour un dummy gate
    """


    NQUBITS = 1
    NAME = GEN_NAME = "H"


    def __init__(self):
        pass

    def __str__(self):
        return "[DUMMY]"

    def is_pauli(self):
        raise NotImplementedError("Dummy class")

    def is_clifford(self):
        raise NotImplementedError("Dummy class")

    def nbqubits(self):
        raise NotImplementedError("Dummy class")
    
    def to_qiskit(self, qubits, circuit):
        raise NotImplementedError("Dummy class")

    def unitary_matrix(self):
        raise NotImplementedError("DummyGate: pas de matrice unitaire")




class ParallelCircuit:
    """Classe proposant une représentation d'un circuit en séparant les données 
    de chaque qubit sur sa propre liste.



    Attributes:
        qubitCircuits (list[LinkedList[ParallelOp]]): Liste des listes d'instructions pour chaque qubit. 
            Attention les listes de chaque qubit commence par un DummyGate (utile pour l'itérateur).
        nbqubits (int): Nombre de qubits.
    """

    qubitCircuits: list[LinkedList[ParallelOp]]
    nbqubits: int

    def __init__(self, nbQubits:int) -> None:
        self.nbqubits = nbQubits
        self.qubitCircuits = [LinkedList() for _ in range(nbQubits)]
        # Initialiser les listes avec un DummyGate
        for qubit in range(nbQubits):
            self.qubitCircuits[qubit].prepend(*ParallelOp.from_gate(DummyGate()))

    def add_op(self, op: Op):
        """Ajoute une porte à un qubit spécifique dans le circuit.
        Args:
            op (Op): La porte à ajouter au qubit.
        """
        for node, qubit in zip(ParallelOp.from_gate(op.gate), op.qubits):
            self.qubitCircuits[qubit].append(node)


    @staticmethod
    def from_oplist(oplist: OpList) -> 'ParallelCircuit':
        """Convertit un `OpList` en un `ParallelCircuit`.

        Args:
            oplist (OpList): Les portes linéarisées.

        Returns:
            ParallelCircuit: Le circuit parallelisé.
        """
        p_circ = ParallelCircuit(oplist.nbqubits)
        for op in oplist:
            p_circ.add_op(op)
        return p_circ
    
    def to_oplist(self) -> OpList:
        """Convertit le `ParallelCircuit` en l'`OpList` équivalente.

        Returns:
            oplist (OpList): Les portes linéarisées.
        """

        class Converter(NaifLayerOrderer):
            oplist: OpList = None

            def link(self, iter_parallel: IterParallel) -> None:
                super().link(iter_parallel)
                self.oplist = OpList(iter_parallel.nbqubits)
            
            def update_forward(self, op: Op):
                self.oplist.append(op)
        
        conv = Converter()
        copy_it = IterParallel(self, conv)
        while copy_it.get_next():
            pass
        return conv.oplist
    
    def true_swap(self, pos1: Node['ParallelOp'], pos2: Node['ParallelOp']) -> tuple[Node['ParallelOp'], Node['ParallelOp']]:
        """Crée une nouvelle opération `SWAP` qui se place après les 2 noeuds.
        Les instrcutions qui suivent sont également swapper pour garder une éxécution équivalente.
        
        Args:
            pos1 (Node['ParallelOp']): Le premier noeud.
            pos2 (Node['ParallelOp']): Le deuxième noeud.

        Returns:
            new_pos (tuple[Node['ParallelOp'], Node['ParallelOp']]): Les deux nouveaux noeuds.
        """
        p_ops = ParallelOp.from_gate(SWAP())
        new_node1, new_node2 = Node(p_ops[0]), Node(p_ops[1])
        save_node1, save_node2 = pos1.next, pos2.next

        pos1.next, pos2.next = new_node1, new_node2
        new_node1.next, new_node2.next = save_node2, save_node1
        return new_node1, new_node2

    def copy(self) -> 'ParallelCircuit':
        return ParallelCircuit.from_oplist(self.to_oplist())
    
    @staticmethod
    def replace_between(replacer: 'ParallelCircuit', start: 'IterParallel', end: 'IterParallel' = None) -> None:
        """Remplace les opérations entre deux itérateurs par celle d'un autre circuit.
        Attention aucune vérifiaction quand à la validité de l'opération n'est faite.
        
        Args:
            replacer (ParallelCircuit): Circuit de remplacement
            start (IterParallel): Itérateur de départ
            end (IterParallel): Itérateur d'arrivée
        """
        if end is None:
            end = start
        for qline, ns, ne in zip(replacer.qubitCircuits, start.head_iter, end.head_iter):
            if qline.head == qline.tail:
                continue # On ne fait rien si la ligne du qubit est vide
            ns.next = qline.head.next # On ignore le dummy
            qline.tail.next = ne.next

    @staticmethod
    def extract_sub_circuit(start: 'IterParallel', extract_qubits: list[int] | None = None) -> tuple['ParallelCircuit', tuple['IterParallel', 'IterParallel']]:
        """Extrait un sous-circuit depuis `start` sur les qubits de `extract_qubits`.

        Args:
            start (IterParallel): Itérateur de départ
            extract_qubits (list[int]): Les qubits d'extraction.

        Returns:
            sub_circuit (ParallelCircuit): Le sous-circuit extrait.
            start_iter (IterParallel): L'itérateur de départ de l'extraction (`== start`).
            end_iter (IterParallel): L'itérateur de fin de l'extraction.
        """

        if extract_qubits is None:
            extract_qubits = list(range(start.nbqubits))

        class Extractor(NaifLayerOrderer):
            pcirc: ParallelCircuit = None

            def link(self, iter_parallel: IterParallel) -> None:
                super().link(iter_parallel)
                self.pcirc = ParallelCircuit(iter_parallel.nbqubits)
            
            def update_forward(self, op: Op):
                self.pcirc.add_op(op)
        
        extr = Extractor()
        iterator = start.copy()
        iterator.set_layer_orderer(extr)
        while iterator.get_next(extract_qubits):
            pass
        return extr.pcirc, (start, iterator)

    def __str__(self):
        import networkx as nx
        circuit = Circuit(self.nbqubits, nx.Graph())
        circuit.ops = self.to_oplist()
        return circuit.__str__()





class LayerOrderer(ABC):

    ref_iter: 'IterParallel'

    def __init__(self) -> None:
        pass

    def link(self, iter_parallel: 'IterParallel') -> None:
        """Lie l'objet à son itérateur.

        Args:
            iter_parallel (IterParallel): L'itérateur auquel lié.
        """
        self.ref_iter = iter_parallel

    def data(self, q: int) -> dict:
        """Retourne la donnée associée à un qubit.

        Args:
            q (int): Le numéro du qubit.

        Returns:
            dict[str, Any]: La donnée associée au qubit.
        """
        return self.ref_iter.qubit_datas[q]

    def copy(self) -> Self:
        other = type(self)()
        other.link(self.ref_iter)
        return other

    @abstractmethod
    def update_forward(self, op: Op) -> None:
        pass

    @abstractmethod
    def choose_next(self, possible_gates: list[Op]) -> Op:
        pass



class NaifLayerOrderer(LayerOrderer):
    def update_forward(self, op: Op) -> None:
        pass

    def choose_next(self, possible_gates: list[Op]) -> Op:
        return possible_gates[0]



class IterParallel:
    """Iterateur sur la classe `ParallelCircuit`.

    Attributes:
        nbqubits (int): Le nombre de qubits du circuit.
        ref_pcirc (ParallelCircuit): Le circuit parallèle sur lequel on itère.
        head_iter (list[Node['ParallelOp']]): L'itérateur sur les opérations du circuit.
        qubitDatas (list[dict]): Les données des qubits.
    """

    nbqubits: int
    ref_pcirc: ParallelCircuit
    head_iter: list[Node[ParallelOp]]
    qubit_datas: list[dict]
    layer_orderer: LayerOrderer

    only2q: bool


    def __init__(self, pcirc: ParallelCircuit, layer_orderer: LayerOrderer | Type[LayerOrderer] = NaifLayerOrderer, only2q: bool = True) -> None:
        """Initialise un IterParallel.

        Args:
            pcirc (ParallelCircuit): Le circuit parallèle sur lequel on itère.
            layer_orderer (LayerOrderer): Le layer_orderer à utiliser pour ordonner les opérations.
            only2q (bool): Si True (valeur par défaut), on ne prend que les opérations de 2 qubits.
        """
        self.nbqubits = pcirc.nbqubits
        self.ref_pcirc = pcirc
        self.head_iter = [oplist.head for oplist in pcirc.qubitCircuits]
        self.qubit_datas = [{} for _ in range(self.nbqubits)]
        if isinstance(layer_orderer, type):
            layer_orderer = layer_orderer()
        self.layer_orderer = layer_orderer
        self.layer_orderer.link(self)
        self.only2q = only2q

    def set_layer_orderer(self, layer_orderer: LayerOrderer | Type[LayerOrderer]) -> None:
        """Change le layer_orderer utilisé par l'itérateur.
        
        Args:
            layer_orderer (LayerOrderer | Type[LayerOrderer]): Le nouveau layer_orderer.
        """
        if isinstance(layer_orderer, type):
            layer_orderer = layer_orderer()
        self.layer_orderer = layer_orderer
        self.layer_orderer.link(self)

    def copy(self) -> Self:
        """Copie l'itérateur."""
        other = type(self)(self.ref_pcirc, self.layer_orderer.copy())
        other.head_iter = self.head_iter.copy()
        other.qubit_datas = self.qubit_datas.copy()
        other.only2q = self.only2q
        return other

    def get_layer(self) -> list[Op]:
        """Renvoie la liste des opérations réalisables au niveau de l'itérateur.
        
        Returns:
            list[Op]: La liste des opérations réalisables au niveau de l'itérateur.
        """
        if self.only2q:
            return self.explore_for_2q()
        return self._calc_layer()

    def explore_for_2q(self, selected_qubits: Iterable[int] | None = None) -> list[Op]:
        """Explore le circuit parallélisé jusqu'à ce qu'il n'y ait plus que des portes à 2 qubits devant.

        Returns:
            list[Op]: Les portes à deux qubits pouvant être éxécutés.
        """
        if not selected_qubits:
            selected_qubits = range(self.nbqubits)
        selected_qubits = set(selected_qubits)

        w_qubit = 0
        while w_qubit<self.nbqubits:
            # Qubit ignoré OU Fin des opérations sur le qubit OU Porte à 2 qubits
            if not w_qubit in selected_qubits or not self.head_iter[w_qubit].next or self._get_pop(w_qubit).gate.NQUBITS == 2: 
                w_qubit += 1
            # Traite la porte à un qubit
            else:
                self.forward(Op(self._get_pop(w_qubit).gate, w_qubit))

        return self._calc_layer()
    
    def forward(self, op: Op):
        """Avance la tête de lecture et met à jour le circuit parallélisé.
        
        Args:
            op (Op): L'opération où l'on avance la tête de lecture.
        """
        qubit1 = op.qubits[0]

        # Avance la tête de lecture
        if len(op.qubits) == 1:
            assert self._get_pop(qubit1).gate.NQUBITS == 1

            self.head_iter[qubit1] = self.head_iter[qubit1].next

        else:
            qubit2 = op.qubits[1]

            assert self._get_pop(qubit1).gate.NQUBITS == 2
            assert self._get_pop(qubit1).id == self._get_pop(qubit2).id

            self.head_iter[qubit1] = self.head_iter[qubit1].next
            self.head_iter[qubit2] = self.head_iter[qubit2].next

        # Met à jour les dictionnaires
        self.layer_orderer.update_forward(op)

    
    def get_next(self, selected_qubits: Iterable[int] | None = None) -> Op | None:
        """Donne la prochaîne opération de l'itérateur.

        Args:
            selected_qubits(Iterable[int] | None): Les qubits sélectionnés. Si non spécifié, tous sont considérées.
        
        Returns:
            next_op(Op | None): La prochaîne opération. Vaut None si il n'y en a plus.
        """
        if self.only2q:
            pos_gates = self.explore_for_2q()
        else:
            pos_gates = self.get_layer()
        
        if selected_qubits:
            selected_qubits = set(selected_qubits)
            pos_gates = [gate for gate in pos_gates if selected_qubits.issuperset(gate.qubits)]
        
        if len(pos_gates) == 0: # Fin du circuit
            return None
        
        # Choisit une des portes a 2 qubits
        choosed_op = self.layer_orderer.choose_next(pos_gates)

        # Avance la tête de lecture
        self.forward(choosed_op)

        return choosed_op
    
    def get_next_k(self, k: int, selected_qubits: Iterable[int] | None = None) -> list[Op]:
        """Donne les prochaines opérations de l'itérateur.

        Args:
            k (int): Le nombre de prochaines opérations à obtenir.
            selected_qubits (Iterable[int]): Les qubits sélectionnés.

        Returns:
            liste(list[Op]): Les prochaines opérations.
        """
        res = []
        for i in range(k):
            res.append(self.get_next(selected_qubits))
        return res
    
    def _get_pop(self, q: int) -> ParallelOp:
        """Renvoie l'opération sur le qubit au nieveau de l'itérateur."""
        return self.head_iter[q].next.value

    def _calc_layer(self) -> list[Op]:
        pos_ops: list[Op] = []
        next_head_iter = [(q,node.next) for q,node in enumerate(self.head_iter) if node.next]
        found_ids = {}
        for q, node in next_head_iter:
            if node.value.gate.NQUBITS == 1:
                pos_ops.append(Op(node.value.gate, q))
            else:
                nghb_id = found_ids.get(node.value.id, None)
                if nghb_id is not None:
                    if node.value.first:
                        pos_ops.append(Op(node.value.gate, q, nghb_id))
                    else:
                        pos_ops.append(Op(node.value.gate, nghb_id, q))
                else:
                    found_ids[node.value.id] = q
        return pos_ops

    def get_all_layers(self) -> list[list[Op]]:
            """Renvoie la liste des layers après l'itérateur.
            
            Returns:
                list[list[Op]]: La liste des layers d'opérations après l'itérateur.
            """
            workit = self.copy()
            workli = workit.get_layer()
            layers = [workli]
            while  len(workli) != 0 : ###### Que se passe t'il quand on avance après le circuit dans forward
                try :
                    for op in workli : 
                        workit.forward(op)
                    workli = workit.get_layer()
                except Exception as e :
                    break
                layers.append(workli)
            return layers

    

    



def valid_parallel_conv(circuit: Circuit) -> bool:
    from qiskit.quantum_info import Operator
    cq1 = circuit.to_qiskit()
    logger.debug(str(cq1))
    try:
        pcirc = ParallelCircuit.from_oplist(circuit.get_ops())
    except ValueError as e:
        logger.warning(str(e.args[0]))
        logger.debug("Ignore : porte à 3 qubits")
        return True
    c2 = Circuit(circuit.nbqubits, circuit.topo)
    c2.ops = pcirc.to_oplist()
    cq2 = c2.to_qiskit()
    op1 = Operator(cq1)
    op2 = Operator(cq2)
    return op1.equiv(op2)