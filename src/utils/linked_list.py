from typing import Generic, TypeVar

T = TypeVar('T')

class Node(Generic[T]):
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

    def append(self, value: T):
        """Ajoute un nouvel élément à la fin de la liste."""
        new_node = Node(value)
        if not self.head:
            self.head = new_node
            self.tail = new_node
        else:
            self.tail.next = new_node
            self.tail = new_node
        self.length += 1


    def prepend(self, value: T):
        """Ajoute un nouvel élément au début de la liste."""
        new_node = Node(value)
        if not self.head:
            self.head = new_node
            self.tail = new_node
        else:
            new_node.next = self.head
            self.head = new_node
        self.length += 1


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

    def __repr__(self):
        return self.display()

    def __iter__(self):
        current = self.head
        while current:
            yield current.value
            current = current.next