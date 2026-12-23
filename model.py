"""Small float32 MLP; NumPy training with Adam and cross-entropy."""
import numpy as np

def init_model(seed=42, hidden=16):
    rng = np.random.default_rng(seed)
    return {
        "w1": (rng.standard_normal((hidden,784)) * np.sqrt(2/784)).astype(np.float32),
        "b1": np.zeros(hidden, np.float32),
        "w2": (rng.standard_normal((10,hidden)) * np.sqrt(2/hidden)).astype(np.float32),
        "b2": np.zeros(10, np.float32),
    }

def forward(x, p):
    z1 = x @ p["w1"].T + p["b1"]
    h = np.maximum(z1, 0)
    z2 = h @ p["w2"].T + p["b2"]
    return z1, h, z2

def train(x, y, xv, yv, epochs, seed, batch_size=256, lr=0.003):
    rng = np.random.default_rng(seed)
    p = init_model(seed)
    m = {key: np.zeros_like(v) for key,v in p.items()}
    v = {key: np.zeros_like(a) for key,a in p.items()}
    step = 0
    history = []
    best = None
    best_acc = -1.0
    for epoch in range(1, epochs+1):
        permutation = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(x), batch_size):
            ids = permutation[start:start+batch_size]
            xb, yb = x[ids], y[ids]
            z1, h, logits = forward(xb, p)
            scores = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            loss_sum -= float(np.log(np.maximum(probs[np.arange(len(ids)), yb], 1e-20)).sum())
            probs[np.arange(len(ids)), yb] -= 1
            probs /= len(ids)
            dh = (probs @ p["w2"]) * (z1 > 0)
            grads = {"w2": probs.T @ h, "b2": probs.sum(axis=0),
                     "w1": dh.T @ xb, "b1": dh.sum(axis=0)}
            step += 1
            for key in p:
                m[key] = 0.9*m[key] + 0.1*grads[key]
                v[key] = 0.999*v[key] + 0.001*grads[key]**2
                p[key] -= lr*(m[key]/(1-0.9**step))/(np.sqrt(v[key]/(1-0.999**step))+1e-8)
        acc = float(np.mean(forward(xv,p)[2].argmax(axis=1)==yv))
        history.append({"epoch":epoch,"training_loss":loss_sum/len(x),"validation_accuracy":acc})
        if acc > best_acc:
            best_acc = acc
            best = {key:a.copy() for key,a in p.items()}
        print(f"Epoch {epoch:02d}/{epochs}: loss={loss_sum/len(x):.5f}, val_accuracy={acc:.2%}", flush=True)
    return best, history
