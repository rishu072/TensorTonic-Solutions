import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    
    result = [list(col) for col in zip(*A)]
    return np.array(result)