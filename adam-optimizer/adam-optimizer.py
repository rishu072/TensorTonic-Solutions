import numpy as np
def adam_step(param, grad, m, v, t, lr,
              beta1=0.9, beta2=0.999, eps=1e-8):
    
    param = np.asarray(param, dtype=np.float64)
    grad  = np.asarray(grad,  dtype=np.float64)
    m     = np.asarray(m,     dtype=np.float64)
    v     = np.asarray(v,     dtype=np.float64)

    # first moment
    m_new = beta1 * m + (1.0 - beta1) * grad

    # second moment
    v_new = beta2 * v + (1.0 - beta2) * (grad * grad)

    # bias correction (t is 1-based)
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)

    # parameter update
    param_new = param - lr * m_hat / (np.sqrt(v_hat) + eps)

    return param_new, m_new, v_new