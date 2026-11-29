def gradient_descent_quadratic(a, b, c, x0, lr, steps):
    x = float(x0)
    two_a_lr = 2.0 * a * lr
    lr_b = lr * b
    for _ in range(steps):
        dx = two_a_lr * x + lr_b
        x -= dx
        if abs(dx) < 1e-15:
            break
    return x