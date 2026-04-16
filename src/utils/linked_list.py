from typing import Generic, TypeVar, Self

T = TypeVar('T')

class Node(Generic[T]):

    value: T
    next: 'Node[T] | None'

    def __init__(self, value: T):
        self.value = value
        self.next = None
    
    def __str__(self):
        return str(self.value)


class LinkedList(Generic[T]):
    """
    Implémentation d'une liste chaînée simple.
    """
    @staticmethod
    def from_list(values: list[T]) -> 'LinkedList[T]':
        ll = LinkedList[T]()
        for value in values:
            ll.append(value)
        return ll

    def __init__(self):
        self.head = None
        self.tail = None
        self.length = 0

    def append_node(self, node: Node[T]):
        """Ajoute un nœud à la fin de la liste."""
        if not self.head:
            self.head = node
            self.tail = node
        else:
            self.tail.next = node
            self.tail = node
        self.length += 1

    def append(self, value: T):
        """Ajoute un nouvel élément à la fin de la liste."""
        self.append_node(Node(value))

    def prepend_node(self, node: Node[T]):
        """Ajoute un nœud au début de la liste."""
        if not self.head:
            self.head = node
            self.tail = node
        else:
            node.next = self.head
            self.head = node
        self.length += 1

    def prepend(self, value: T):
        """Ajoute un nouvel élément au début de la liste."""
        self.prepend_node(Node(value))

    def front(self) -> T | None:
        """Retourne la valeur du premier élément de la liste sans l'enlever."""
        if not self.head:
            return None
        return self.head.value

    def pop_front(self) -> T | None:
        """Supprime le premier élément de la liste et retourne sa valeur."""
        if not self.head:
            return None
        value = self.head.value
        self.head = self.head.next
        if self.head is None:
            self.tail = None
        self.length -= 1
        return value

    def insert(self, node: Node[T], value: T):
        """Insère un élément après le nœud donné. Retourne le nœud inséré."""
        new_node = Node(value)
        if node is None or not self.head:
            new_node.next = self.head
            self.head = new_node
            if self.tail is None:
                self.tail = new_node
        else:    
            new_node.next = node.next
            node.next = new_node
            if new_node.next is None:
                self.tail = new_node
        self.length += 1
        return new_node


    def insert_sublist(self, node: Node[T], sublist:'LinkedList[T]'):
        """
        Insère une sous-liste après le nœud donné. Retourne le dernier noeud de la liste insérée.
        Modifie la sous-liste.
        """
        for subnode in sublist:
            node = self.insert(node, subnode)
        
        return node
    

    def delete_next(self, prev: Node[T]):
        """Supprime le nœud suivant le nœud donné."""
        if prev is None or prev.next is None:
            return
        to_delete = prev.next
        prev.next = to_delete.next
        if to_delete == self.tail:
            self.tail = prev
        self.length -= 1

    def display(self):
        elems = []
        current = self.head
        while current:
            elems.append(str(current.value))
            current = current.next
        return " ; ".join(elems)

    def copy(self) -> Self:
        import copy
        new_list = type(self)()
        for elem in self:
            new_list.append(copy.deepcopy(elem))
        return new_list
    
    def reverse(self) -> None:
        """Inverse la liste en place."""
        prev = None
        current = self.head
        self.tail = self.head 
        while current:
            next_node = current.next  
            current.next = prev       
            prev = current            
            current = next_node       
        self.head = prev  

    def __repr__(self):
        return self.display()

    def __iter__(self):
        current = self.head
        while current:
            yield current.value
            current = current.next