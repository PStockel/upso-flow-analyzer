

import numpy as np
import matplotlib.pyplot as plt



t = np.linspace(0, 2 * np.pi, 100)

y = np.sin(2*np.pi*1.0*t) + 0.5*np.sin(2*np.pi*3.0*t)+ 0.3*np.sin(2*np.pi*5.0*t) 


K =6
X0 = np.vstack([np.sin(2*np.pi*f*t) for f in range(1,K+1)]).T + 0.1*np.random.randn(len(t), K)

X1 = np.vstack([np.sin(2*np.pi*f*t) for f in range(1,K+1)]).T + 0.1*np.random.randn(len(t), K)

N = 3



mu_X = np.mean(X0, axis=0)
mu_y = np.mean(y)

X0 = X0-mu_X
y = y - mu_y

X1 = X1-mu_X


plt.figure()
for i in range(K):
    plt.subplot(K, 1, i+1)
    plt.plot(X0[:, i])
plt.suptitle("Original signals")

V = []

idx_list = []
for i in range(N):

    C = np.dot(X0.T,y)
    idx = np.argmax(np.abs(C))
    v = X0[:, idx].copy()

    proj = np.dot(X0.T, v)/np.dot(v, v)
    X0 = X0 - np.outer(proj, v).T

    idx_list.append(idx)
    V.append(v)

plt.figure()
for i in range(K):
    plt.subplot(K, 1, i+1)
    plt.plot(X0[:, i])
plt.suptitle("Orthogonalized signals")


plt.figure()
for i in range(N):
    plt.subplot(N, 1, i+1)
    plt.plot(V[i])
plt.suptitle("chosen signals")



for i in range(N):
    idx = idx_list[i]
    v = X1[:, idx].copy()
    proj = np.dot(X1.T, v)/np.dot(v, v)
    X1 = X1 - np.outer(proj, v).T
    V.append(v)


plt.figure()
for i in range(K):
    plt.subplot(K, 1, i+1)
    plt.plot(X1[:, i])
plt.suptitle("Inference: Orthogonalized signals")


plt.figure()
for i in range(N):
    plt.subplot(N, 1, i+1)
    plt.plot(V[i])
plt.suptitle("Inference: chosen signals")

plt.show()