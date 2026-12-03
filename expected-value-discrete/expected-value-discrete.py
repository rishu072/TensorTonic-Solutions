import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    
    x_arr = np.array(x, dtype=float)
    p_arr = np.array(p, dtype=float)
    return float(np.sum(x_arr * p_arr))