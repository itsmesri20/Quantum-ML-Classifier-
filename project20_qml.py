# pip install qiskit qiskit-machine-learning scikit-learn matplotlib
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA

def prepare(X, y, use_pca=False):
    a, b, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    if use_pca:
        s = StandardScaler().fit(a)
        p = PCA(n_components=4).fit(s.transform(a))
        a, b = p.transform(s.transform(a)), p.transform(s.transform(b))
    m = MinMaxScaler((0, np.pi), clip=True).fit(a)
    return m.transform(a), m.transform(b), ya, yb

def kernels(a, b, alpha):
    fm = zz_feature_map(a.shape[1], reps=2, entanglement="linear")
    qk = FidelityQuantumKernel(feature_map=fm)
    return qk.evaluate(alpha * a), qk.evaluate(alpha * b, alpha * a)

def run_svms(a, b, ya, yb):
    for name in ("linear", "rbf"):
        print(name, SVC(kernel=name).fit(a, ya).score(b, yb))

    K, Kt = kernels(a, b, 1.0)                 # QSVC without tuning
    print("QSVC", SVC(kernel="precomputed").fit(K, ya).score(Kt, yb))

    best = None                                # tune alpha on training data only
    for alpha in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        K, Kt = kernels(a, b, alpha)
        cv = cross_val_score(SVC(kernel="precomputed"), K, ya, cv=5).mean()
        if best is None or cv > best[0]:
            best = (cv, alpha, K, Kt)
    _, alpha, K, Kt = best
    acc = SVC(kernel="precomputed").fit(K, ya).score(Kt, yb)
    print("Tuned QSVC", acc, "alpha =", alpha)

def run_vqc(a, b, ya, yb):
    losses = []
    n = a.shape[1]
    model = VQC(feature_map=zz_feature_map(n, reps=2, entanglement="linear"),
                ansatz=real_amplitudes(n, reps=3),        # 4n trainable angles
                optimizer=COBYLA(maxiter=150),
                initial_point=np.random.default_rng(42).uniform(0, 2 * np.pi, 4 * n),
                callback=lambda weights, loss: losses.append(loss))
    model.fit(a, ya)
    print("VQC", model.score(b, yb))
    plt.figure(); plt.plot(losses); plt.xlabel("Iteration"); plt.ylabel("Loss"); plt.show()
    return model

wine = load_wine()
keep = wine.target < 2                                     # classes 0 and 1
datasets = {
    "moons": prepare(*make_moons(120, noise=0.15, random_state=42)),
    "circles": prepare(*make_circles(120, noise=0.10, factor=0.5, random_state=42)),
    "wine": prepare(wine.data[keep], wine.target[keep], use_pca=True)}

models = {}
for name, data in datasets.items():
    print("\n---", name, "---")
    run_svms(*data)
    models[name] = run_vqc(*data)

# ---- Kernel-Target Alignment and Projected Quantum Kernel ----
from sklearn.metrics.pairwise import rbf_kernel
from qiskit.quantum_info import Statevector, SparsePauliOp

def kta(K, y):
    T = np.outer(2 * y - 1, 2 * y - 1)
    return np.sum(K * T) / (np.linalg.norm(K) * np.linalg.norm(T))

def projected(X, alpha):
    n = X.shape[1]
    fm = zz_feature_map(n, reps=2, entanglement="linear")
    ops = [SparsePauliOp.from_sparse_list([(p, [q], 1)], num_qubits=n)
           for q in range(n) for p in "XYZ"]
    states = [Statevector(fm.assign_parameters(alpha * x)) for x in X]
    return np.array([[s.expectation_value(o).real for o in ops] for s in states])

best_alpha = {}
for name, (a, b, ya, yb) in datasets.items():
    best = None
    for al in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        F = projected(a, al)
        for g in (0.1, 0.25, 0.5, 1, 2):
            cv = cross_val_score(SVC(kernel="precomputed"), rbf_kernel(F, gamma=g), ya, cv=5).mean()
            if best is None or cv > best[0]:
                best = (cv, al, g, F)
    _, al, g, F = best
    clf = SVC(kernel="precomputed").fit(rbf_kernel(F, gamma=g), ya)
    print(name, "Projected", clf.score(rbf_kernel(projected(b, al), F, gamma=g), yb))
    # same cross-validated alpha as the tuned QSVC
    scores = [(cross_val_score(SVC(kernel="precomputed"), kernels(a, b, x)[0], ya, cv=5).mean(), x)
              for x in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    best_alpha[name] = max(scores, key=lambda t: t[0])[1]
    for x in (1.0, best_alpha[name]):
        print(name, "KTA at alpha", x, kta(kernels(a, b, x)[0], ya))

# ---- Noise (needs: pip install qiskit-aer) and decision boundaries ----
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
noise = NoiseModel()
noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ["cx"])
noise.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.03, 0.97]]))
sim = AerSimulator(noise_model=noise, seed_simulator=42)
fm = zz_feature_map(2, reps=2, entanglement="linear")

def noisy_k(pairs):
    circs = []
    for x, z in pairs:
        qc = fm.assign_parameters(x).compose(fm.assign_parameters(z).inverse())
        qc.measure_all(); circs.append(qc)
    circs = transpile(circs, basis_gates=["cx", "h", "p", "u"], optimization_level=0)
    counts = sim.run(circs, shots=2048).result().get_counts()
    return np.array([c.get("00", 0) / 2048 for c in counts])

def psd(M):
    w, v = np.linalg.eigh((M + M.T) / 2); return (v * w.clip(0)) @ v.T

a, b, ya, yb = datasets["moons"]; al = best_alpha["moons"]; xa, xb = al * a, al * b
K = noisy_k([(x, z) for x in xa for z in xa]).reshape(len(a), len(a))
Kt = noisy_k([(x, z) for x in xb for z in xa]).reshape(len(b), len(a))
d, dt = np.diag(K), noisy_k([(x, x) for x in xb])
print("mean diagonal", d.mean())
print("noisy", SVC(kernel="precomputed").fit(psd(K), ya).score(Kt, yb))
Kn, Ktn = K / np.sqrt(np.outer(d, d)), Kt / np.sqrt(np.outer(dt, d))
print("normalised", SVC(kernel="precomputed").fit(psd(Kn), ya).score(Ktn, yb))

g = np.linspace(0, np.pi, 30); gx, gy = np.meshgrid(g, g); Z = np.c_[gx.ravel(), gy.ravel()]
rbf = SVC(kernel="rbf").fit(a, ya)
Ktr, Kg = kernels(a, Z, al)
qsvc = SVC(kernel="precomputed").fit(Ktr, ya)
preds = [rbf.predict(Z), qsvc.predict(Kg), models["moons"].predict(Z)]
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for axis, pred, title in zip(ax, preds, ["RBF SVM", "QSVC", "VQC"]):
    axis.contourf(gx, gy, pred.reshape(30, 30), alpha=0.3)
    axis.scatter(a[:, 0], a[:, 1], c=ya); axis.scatter(b[:, 0], b[:, 1], c=yb, marker="^")
    axis.set_title(title)
plt.show()
