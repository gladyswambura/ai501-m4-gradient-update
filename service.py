"""Logistic model, loss, gradient and one SGD step (pure functions, no state)."""
import math

EPS = 1e-12


def sigmoid(z):
    """Numerically stable sigmoid: maps any number to a value between 0 and 1."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def predict(w, b, x):
    return sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b)


def loss(w, b, x, y):
    """Log loss for one example (y is 0 or 1)."""
    p = min(max(predict(w, b, x), EPS), 1.0 - EPS)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def gradient(w, b, x, y):
    """Analytic gradient of the log loss: (p - y) * x for weights, (p - y) for bias."""
    err = predict(w, b, x) - y
    return [err * xi for xi in x], err


def sgd_step(w, b, x, y, lr):
    """One update: new_params = params - lr * gradient."""
    gw, gb = gradient(w, b, x, y)
    return [wi - lr * g for wi, g in zip(w, gw)], b - lr * gb


def numerical_gradient(w, b, x, y, h=1e-6):
    """Central finite differences. A marker can repeat this with a calculator."""
    gw = []
    for i in range(len(w)):
        wp, wm = list(w), list(w)
        wp[i] += h
        wm[i] -= h
        gw.append((loss(wp, b, x, y) - loss(wm, b, x, y)) / (2 * h))
    gb = (loss(w, b + h, x, y) - loss(w, b - h, x, y)) / (2 * h)
    return gw, gb


def gradient_check(w, b, x, y):
    """Largest absolute gap between analytic and numerical gradient."""
    aw, ab = gradient(w, b, x, y)
    nw, nb = numerical_gradient(w, b, x, y)
    return max([abs(a - n) for a, n in zip(aw, nw)] + [abs(ab - nb)])
