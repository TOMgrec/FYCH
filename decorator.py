def enforce_type(expected_type, arg_position=1):
    """Decorator pour vérifier qu'un argument a le type attendu.
    
    arg_position = position de l'argument à vérifier (commence à 1 pour self)
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            arg = args[arg_position]
            if not isinstance(arg, expected_type):
                raise TypeError(f"Argument doit être de type {expected_type.__name__}")
            return func(*args, **kwargs)
        return wrapper
    return decorator