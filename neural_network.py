"""
Neural Network from Scratch (sirf NumPy)
========================================

Ye file ek chhota sa neural network banati hai, bina PyTorch ya TensorFlow ke.
Har step ko Roman Urdu + English comments se samjhaya gaya hai.

Chalane ka tareeqa:
    pip install numpy
    python neural_network.py

Network do kaam seekhega:
    1. XOR  - ek mashhoor puzzle jo seedhi line (linear model) se hal nahi hota
    2. Circle - point circle ke andar hai ya bahar?
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1) Activation functions
#    Neuron ka "on/off switch". Ye non-linearity laate hain, warna poora
#    network sirf ek seedhi line ban kar reh jata.
# ---------------------------------------------------------------------------

def sigmoid(z):
    """Kisi bhi number ko 0 aur 1 ke beech squeeze kar deta hai (probability)."""
    return 1.0 / (1.0 + np.exp(-z))


def tanh(z):
    """-1 aur +1 ke beech output. Hidden layers ke liye achha kaam karta hai."""
    return np.tanh(z)


def tanh_derivative(a):
    """tanh ka derivative (slope). `a` already tanh(z) hai."""
    return 1.0 - a ** 2


# ---------------------------------------------------------------------------
# 2) Neural Network class
# ---------------------------------------------------------------------------

class NeuralNetwork:
    """
    Structure (layers):

        input  --->  hidden layer  --->  output
       (x1,x2)       (tanh neurons)      (sigmoid: 0..1)

    - Weights (W): connections ki "taaqat". Badi weight = mazboot connection.
    - Bias (b): har neuron ka apna "offset", jaise y = mx + c mein c.
    """

    def __init__(self, n_inputs, n_hidden, n_outputs, seed=42):
        rng = np.random.default_rng(seed)
        # Shuru mein weights chhote random numbers hote hain.
        # Agar sab zero hon to sab neurons ek jaisa seekhenge (bekaar).
        self.W1 = rng.normal(0, 1, (n_inputs, n_hidden)) * np.sqrt(1 / n_inputs)
        self.b1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(0, 1, (n_hidden, n_outputs)) * np.sqrt(1 / n_hidden)
        self.b2 = np.zeros((1, n_outputs))

    # -----------------------------------------------------------------------
    # FORWARD PASS: input se output tak data "aage" bhejna
    # -----------------------------------------------------------------------
    def forward(self, X):
        # Step 1: input * weights + bias  (har hidden neuron ka total signal)
        self.z1 = X @ self.W1 + self.b1
        # Step 2: activation lagao (neuron kitna "fire" hua)
        self.a1 = tanh(self.z1)
        # Step 3: hidden -> output
        self.z2 = self.a1 @ self.W2 + self.b2
        # Step 4: sigmoid se 0..1 probability
        self.a2 = sigmoid(self.z2)
        return self.a2

    # -----------------------------------------------------------------------
    # LOSS: network kitna galat hai? (kam = behtar)
    # Binary cross-entropy: ghalat aur confident jawab ko zyada saza deta hai.
    # -----------------------------------------------------------------------
    @staticmethod
    def loss(y_pred, y_true):
        eps = 1e-9  # log(0) se bachne ke liye
        return -np.mean(y_true * np.log(y_pred + eps)
                        + (1 - y_true) * np.log(1 - y_pred + eps))

    # -----------------------------------------------------------------------
    # BACKPROPAGATION: ghalti ko peeche ki taraf bhejna, aur har weight ko
    # batana ke usay kis taraf aur kitna badalna hai (gradient).
    # Ye "chain rule" (calculus) ka kamaal hai.
    # -----------------------------------------------------------------------
    def backward(self, X, y, learning_rate):
        m = X.shape[0]  # examples ki tadaad

        # Output layer ki ghalti.
        # (sigmoid + cross-entropy ka derivative mil kar simple ho jata hai)
        dz2 = self.a2 - y
        dW2 = self.a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        # Ghalti ko hidden layer tak peeche bhejo
        da1 = dz2 @ self.W2.T
        dz1 = da1 * tanh_derivative(self.a1)
        dW1 = X.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        # GRADIENT DESCENT: weights ko ghalti ki ULTI taraf thoda sa khiskao.
        # Jaise pahar se neeche utarna: har qadam dhalaan ki taraf.
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    # -----------------------------------------------------------------------
    # TRAINING LOOP: forward -> loss -> backward, baar baar
    # -----------------------------------------------------------------------
    def train(self, X, y, epochs=5000, learning_rate=0.5, print_every=1000):
        history = []
        for epoch in range(epochs + 1):
            y_pred = self.forward(X)
            current_loss = self.loss(y_pred, y)
            history.append(current_loss)
            self.backward(X, y, learning_rate)

            if epoch % print_every == 0:
                acc = self.accuracy(X, y)
                print(f"  epoch {epoch:5d} | loss {current_loss:.4f} | accuracy {acc:6.1%}")
        return history

    def predict(self, X):
        """Probability > 0.5 ho to 1, warna 0."""
        return (self.forward(X) > 0.5).astype(int)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)


# ---------------------------------------------------------------------------
# 3) Datasets
# ---------------------------------------------------------------------------

def xor_data():
    """XOR: output 1 sirf tab jab dono inputs alag hon."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
    return X, y


def circle_data(n=400, seed=0):
    """Random points; label 1 agar point circle (radius 0.6) ke andar ho."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = (np.sum(X ** 2, axis=1) < 0.6 ** 2).astype(float).reshape(-1, 1)
    return X, y


# ---------------------------------------------------------------------------
# 4) Demo
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Demo 1: XOR seekhna (2 inputs -> 4 hidden -> 1 output)")
    print("=" * 60)
    X, y = xor_data()
    nn = NeuralNetwork(n_inputs=2, n_hidden=4, n_outputs=1)
    nn.train(X, y, epochs=5000, learning_rate=0.5)

    print("\n  Natije (results):")
    probs = nn.forward(X)
    for xi, yi, pi in zip(X, y, probs):
        print(f"    input {xi.astype(int)} -> sahi jawab {int(yi[0])}, "
              f"network ka andaza {pi[0]:.3f}")

    print()
    print("=" * 60)
    print("Demo 2: Circle ke andar ya bahar? (2 -> 8 hidden -> 1)")
    print("=" * 60)
    X, y = circle_data(n=400)
    # Data ko train (80%) aur test (20%) mein baanto.
    # Test data network ne kabhi nahi dekha: asal imtihaan yahi hai.
    split = int(0.8 * len(X))
    X_train, y_train, X_test, y_test = X[:split], y[:split], X[split:], y[split:]

    nn2 = NeuralNetwork(n_inputs=2, n_hidden=8, n_outputs=1, seed=1)
    nn2.train(X_train, y_train, epochs=5000, learning_rate=1.0)
    print(f"\n  Test accuracy (naya data): {nn2.accuracy(X_test, y_test):.1%}")

    # Ek chhota ASCII "map": network ke hisaab se circle kahan hai
    print("\n  Network ka banaya hua map (# = andar, . = bahar):")
    for gy in np.linspace(1, -1, 15):
        row = ""
        for gx in np.linspace(-1, 1, 31):
            row += "#" if nn2.predict(np.array([[gx, gy]]))[0, 0] else "."
        print("    " + row)


if __name__ == "__main__":
    main()
