"""
Gradient Descent, from scratch.
Watch a model learn one step at a time -- the idea behind all of deep learning.

Two demos:
  1) descend a simple 'bowl'  ->  shows the intuition (the mountain / valley)
  2) fit a line to data       ->  shows it doing real work (learning weights)

Run:  python gradient_descent.py
Requires: numpy, matplotlib   (pip install -r requirements.txt)

Author: Danish Shabbir
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# DEMO 1 -- Descend a bowl:  f(w) = (w - 3)^2
# The lowest point is at w = 3. Gradient descent should walk there on its own.
# ----------------------------------------------------------------------
def demo_bowl(learning_rate=0.1, epochs=25, start=-4.0):
    f = lambda w: (w - 3) ** 2        # the "error" surface (our mountain)
    grad = lambda w: 2 * (w - 3)      # its slope at any point

    w = start
    history = [w]
    print("\n=== DEMO 1: descending the bowl f(w) = (w-3)^2 ===")
    for epoch in range(epochs):
        g = grad(w)                   # which way is downhill, and how steep
        w = w - learning_rate * g     # THE UPDATE RULE: w <- w - eta * grad
        history.append(w)
        print(f"epoch {epoch+1:2d} | w = {w:7.4f} | loss = {f(w):8.5f} | grad = {g:8.4f}")

    print(f"Reached w = {w:.4f} (true minimum is 3.0)")

    # plot the path taken down the curve
    xs = np.linspace(-5, 11, 400)
    plt.figure(figsize=(8, 5))
    plt.plot(xs, f(xs), linewidth=2, label="error surface  f(w)")
    hw = np.array(history)
    plt.plot(hw, f(hw), "o-", color="#C9A24B", markersize=6,
             label="gradient descent path")
    plt.scatter([3], [0], color="green", zorder=5, label="minimum (goal)")
    plt.title(f"Walking downhill  (learning rate = {learning_rate})")
    plt.xlabel("w  (the weight)")
    plt.ylabel("loss  (how wrong we are)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("descent_path.png", dpi=120)
    print("saved -> descent_path.png")


# ----------------------------------------------------------------------
# DEMO 2 -- Real work: fit  y = w*x + b  to noisy data using gradient descent.
# This is linear regression, learned the same way a neural net learns.
# ----------------------------------------------------------------------
def demo_linear_regression(learning_rate=0.05, epochs=200, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=100)
    true_w, true_b = 2.0, -1.0
    y = true_w * x + true_b + rng.normal(0, 1.0, size=x.shape)  # add noise

    w, b = 0.0, 0.0          # start knowing nothing
    losses = []
    print("\n=== DEMO 2: fitting a line y = w*x + b with gradient descent ===")
    for epoch in range(epochs):
        y_pred = w * x + b
        error = y_pred - y
        loss = np.mean(error ** 2)               # mean squared error
        losses.append(loss)

        # gradients of the loss w.r.t. each weight
        grad_w = 2 * np.mean(error * x)
        grad_b = 2 * np.mean(error)

        # the same update rule, applied to every weight
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

        if (epoch + 1) % 40 == 0:
            print(f"epoch {epoch+1:3d} | loss = {loss:7.4f} | w = {w:6.3f} | b = {b:6.3f}")

    print(f"learned  w = {w:.3f}, b = {b:.3f}   (true values: w = {true_w}, b = {true_b})")

    # plot loss dropping over epochs -- the model getting better
    plt.figure(figsize=(8, 5))
    plt.plot(losses, linewidth=2, color="#0A1A2F")
    plt.title("Loss falling as the model learns")
    plt.xlabel("epoch")
    plt.ylabel("loss  (mean squared error)")
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=120)
    print("saved -> loss_curve.png")


if __name__ == "__main__":
    # Try changing the learning rate:
    #   too big  (e.g. 1.1) -> it overshoots and blows up
    #   too small(e.g. 0.001)-> it crawls and never arrives
    demo_bowl(learning_rate=0.1, epochs=25, start=-4.0)
    demo_linear_regression(learning_rate=0.05, epochs=200)
    print("\nDone. Open descent_path.png and loss_curve.png to see it learn.")
