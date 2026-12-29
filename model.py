"""Small character-level neural language model built from scratch with numpy.

Architecture: neural n-gram model.
  input = one-hot encoding of the last `context` characters
  hidden = tanh(W1 @ x + b1)
  output = softmax(W2 @ hidden + b2)
Training: mini-batch gradient descent with cross-entropy loss.
"""
import numpy as np
import json
import os


class CharModel:
    def __init__(self, vocab, context=8, hidden=128, seed=42):
        self.vocab = vocab
        self.char2idx = {c: i for i, c in enumerate(vocab)}
        self.idx2char = {i: c for i, c in enumerate(vocab)}
        self.V = len(vocab)
        self.context = context
        self.hidden = hidden
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / (context * self.V + hidden))
        scale2 = np.sqrt(2.0 / (hidden + self.V))
        self.W1 = (rng.standard_normal((hidden, context * self.V)) * scale1).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((self.V, hidden)) * scale2).astype(np.float32)
        self.b2 = np.zeros(self.V, dtype=np.float32)

    def _encode_window(self, chars):
        # chars: list of `context` chars (may include padding)
        x = np.zeros(self.context * self.V, dtype=np.float32)
        for i, c in enumerate(chars):
            idx = self.char2idx.get(c, None)
            if idx is not None:
                x[i * self.V + idx] = 1.0
        return x

    def forward(self, x):
        # x: (batch, context*V)
        z1 = x @ self.W1.T + self.b1  # (batch, hidden)
        h = np.tanh(z1)
        logits = h @ self.W2.T + self.b2  # (batch, V)
        # softmax
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return h, probs

    def train_step(self, X, y, lr=0.01):
        # X: (batch, context*V), y: (batch,) int
        h, probs = self.forward(X)
        batch = X.shape[0]
        # gradient of loss wrt logits
        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1.0
        dlogits /= batch
        # W2, b2
        dW2 = dlogits.T @ h
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ self.W2  # (batch, hidden)
        dz1 = dh * (1.0 - h * h)
        dW1 = dz1.T @ X
        db1 = dz1.sum(axis=0)
        # update
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        # loss
        loss = -np.log(probs[np.arange(batch), y] + 1e-9).mean()
        return float(loss)

    def predict_proba(self, window_chars):
        x = self._encode_window(window_chars).reshape(1, -1)
        _, probs = self.forward(x)
        return probs[0]

    def generate(self, prompt, max_new=80, temperature=0.8):
        # pad prompt to context
        text = prompt
        pad = " " * self.context
        window = list((pad + text)[-self.context:])
        out = ""
        for _ in range(max_new):
            probs = self.predict_proba(window)
            if temperature <= 0:
                idx = int(np.argmax(probs))
            else:
                p = probs / temperature
                p = np.exp(p - p.max())
                p = p / p.sum()
                idx = int(np.random.choice(len(p), p=p))
            ch = self.idx2char[idx]
            if ch == "\n":
                break
            out += ch
            window = window[1:] + [ch]
        return out

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path,
                 W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                 vocab=np.array(list(self.vocab)),
                 context=np.array(self.context),
                 hidden=np.array(self.hidden))

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        vocab = "".join(list(data["vocab"]))
        m = cls(vocab, context=int(data["context"]), hidden=int(data["hidden"]))
        m.W1 = data["W1"]; m.b1 = data["b1"]
        m.W2 = data["W2"]; m.b2 = data["b2"]
        return m