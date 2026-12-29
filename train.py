import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CharModel

DATA_PATH = os.path.join("data", "eye_health.txt")
MODEL_PATH = "model.npz"

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    # Build vocab from characters present in data
    vocab = sorted(set(text))
    # ensure space and newline present
    for c in [" ", "\n"]:
        if c not in vocab:
            vocab.append(c)
    vocab = "".join(vocab)

    context = 12
    hidden = 192
    model = CharModel(vocab, context=context, hidden=hidden, seed=1)

    # Build training examples: window of `context` chars -> next char
    pad = " " * context
    padded = pad + text
    X_list = []
    y_list = []
    for i in range(len(text)):
        window_chars = list(padded[i:i+context])
        target_char = text[i]
        if target_char not in model.char2idx:
            continue
        x = model._encode_window(window_chars)
        y = model.char2idx[target_char]
        X_list.append(x)
        y_list.append(y)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    print(f"Training examples: {len(y)}, vocab size: {model.V}, context: {context}")

    # Shuffle
    rng = np.random.default_rng(0)
    n = len(y)
    batch_size = 64
    epochs = 400
    lr = 0.05

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        Xs = X[perm]
        ys = y[perm]
        epoch_loss = 0.0
        nb = 0
        for start in range(0, n, batch_size):
            xb = Xs[start:start+batch_size]
            yb = ys[start:start+batch_size]
            if len(yb) == 0:
                continue
            loss = model.train_step(xb, yb, lr=lr)
            epoch_loss += loss
            nb += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  loss {epoch_loss/nb:.4f}")

    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # Quick demo
    prompt = "Q: What causes dry eyes? A:"
    print("\n--- demo generation ---")
    print(prompt + model.generate(prompt, max_new=120, temperature=0.0))

if __name__ == "__main__":
    main()