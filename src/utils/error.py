class TranspilerError(Exception):
    pass

class GateError(TranspilerError):
    pass

class InvalidTopologyError(TranspilerError):
    pass

class UnequivalentError(TranspilerError):
    pass
