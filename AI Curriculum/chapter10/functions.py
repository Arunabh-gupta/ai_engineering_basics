def get_horoscope(sign):
    return f"{sign}: Next Tuesday you will befriend a baby otter."

import operator

OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,   # Use operator.floordiv for '//'
    "%": operator.mod,
}

def calculate(a: int, b: int, sign: str):
    if not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("Both 'a' and 'b' must be integers.")
        
    if sign not in OPERATIONS:
        raise ValueError(f"Invalid operator: '{sign}'")
        
    if sign in ("/", "%") and b == 0:
        raise ZeroDivisionError("Cannot divide or modulo by zero.")
        
    return OPERATIONS[sign](a, b)


