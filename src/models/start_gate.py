"""Logistic start gate with thresholds fitted on training negatives."""
import numpy as np


def design(x, mu, sd):
    return np.c_[np.ones(len(x)), np.clip((x-mu)/sd, -5, 5)]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -40, 40)))


def fit(x, y):
    mu, sd = x.mean(0), x.std(0).clip(.001)
    a = design(x, mu, sd)
    b = np.zeros(a.shape[1])
    reg = np.diag([0]+[5]*len(mu))
    for _ in range(30):
        p = sigmoid(a@b)
        h = a.T @ (a*(p*(1-p))[:, None]) + reg
        b -= np.linalg.solve(h, a.T@(p-y)+reg@b)
    score = sigmoid(a@b)
    return mu, sd, b, np.quantile(score[y == 0], [.98, .995], method="higher")


def scores(x, gate, name):
    mu = gate[name+"mu"]
    return sigmoid(design(x[:, :len(mu)], mu, gate[name+"sd"]) @ gate[name+"b"])


def choose(x, gate, name, level=0):
    return (x[:, 0] < .5) & (scores(x, gate, name) > gate[name+"cut"][level])
