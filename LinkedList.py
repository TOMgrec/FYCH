class Node:
    def __init__(self, value):
        self.value = value
        self.next = None


class LinkedList:
    """
    Implémentation d'une liste chaînée simple.
    """
    def __init__(self):
        self.head = None
        self.tail = None 

    def append(self, value):
        """Ajoute un nouvel élément à la fin de la liste."""
        new_node = Node(value)
        if not self.head:
            self.head = new_node
            self.tail = new_node
            return
        self.tail.next = new_node
        self.tail = new_node

    def prepend(self, value):
        """Ajoute un nouvel élément au début de la liste."""
        new_node = Node(value)
        if not self.head:
            self.head = new_node
            self.tail = new_node
        else:
            new_node.next = self.head
            self.head = new_node

    def insert(self, pos, value):
        """Insère un élément à une position donnée (0 = début)."""
        new_node = Node(value)
        if pos <= 0 or not self.head:
            new_node.next = self.head
            self.head = new_node
            if self.tail is None:
                self.tail = new_node
            return

        current = self.head
        index = 0
        while current.next and index < pos - 1:
            current = current.next
            index += 1

        new_node.next = current.next
        current.next = new_node
        if new_node.next is None:
            self.tail = new_node

    def get(self, pos):
        """Renvoie la donnée du nœud à une position donnée."""
        current = self.head
        index = 0
        while current:
            if index == pos:
                return current.value
            current = current.next
            index += 1
        raise IndexError("Position hors de la liste")

    def delete_current(self, prev, current):
        """
        Supprime le nœud `current` de la liste chaînée.
        `prev` est le nœud précédent (ou None si current == head).
        """
        if current is None:
            return None

        # Si on supprime le head
        if prev is None:
            self.head = current.next
            if current == self.tail:
                self.tail = None
            return self.head  # nouveau head pour continuer à itérer

        # Cas général
        prev.next = current.next
        if current == self.tail:
            self.tail = prev

        return prev.next  # retourne le prochain nœud à visiter
    
    def insert_sublist_at_current(self, prev, current, sublist):
        """
        Remplace le nœud `current` par tous les éléments de `sublist`.
        La sous-liste est insérée à la place du nœud courant,
        en conservant le chaînage cohérent.
        """
        # Cas où la sous-liste est vide → équivalent à supprimer current
        if sublist is None or sublist.head is None:
            return self.delete_current(prev, current)

        # Cas où current est le premier élément de la liste principale
        if prev is None:
            sublist.tail.next = current.next
            self.head = sublist.head
            if current == self.tail:
                self.tail = sublist.tail
            return sublist.tail.next

        # Cas général
        prev.next = sublist.head
        sublist.tail.next = current.next

        # Si on remplaçait le dernier élément
        if current == self.tail:
            self.tail = sublist.tail

        return sublist.tail.next

    def display(self):
        elems = []
        current = self.head
        while current:
            elems.append(str(current.value))
            current = current.next
        return " ; ".join(elems)

    def __iter__(self):
        current = self.head
        while current:
            yield current.value
            current = current.next