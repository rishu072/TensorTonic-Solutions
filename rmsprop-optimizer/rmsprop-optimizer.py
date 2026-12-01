import numpy as np

def rmsprop_step(w, g, s, lr, beta, eps):
    w = np.array(w, dtype=float)
    g = np.array(g, dtype=float)
    s = np.array(s, dtype=float)
    
    #accumulator update vectorized
    new_s = beta * s + (1 - beta) * (g * g)
    
    #parameter update vectorized
    new_w = w - lr * g / (np.sqrt(new_s) + eps)
    
    return new_w, new_s