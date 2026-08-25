# Gradient Descent, from scratch

**The one idea behind all of deep learning — in plain Python.**

Every model you've heard of, from fraud detection systems to ChatGPT and Claude,
learns using the same simple idea: **gradient descent**. Start out wrong, measure
*how* wrong, and take a small step in the direction that reduces the error. Repeat.

This repo shows it with no framework and no magic — just NumPy — so you can watch a
model learn, one step at a time.

> Companion to my 60-second explainer video. If you want the intuition first,
> picture a hiker on a mountain in thick fog, feeling their way downhill to the
> valley. The mountain is the model's error; every step down means fewer mistakes.

---

## The update rule

Everything here comes down to one line:

```
w  <-  w  -  eta * grad(L)
```

| Symbol    | Meaning                                        |
|-----------|------------------------------------------------|
| `w`       | the **weights** — what the model tunes         |
| `eta` (η) | the **learning rate** — the step size          |
| `grad(L)` | the **gradient** — the slope of the error `L`  |

Too big a step and you overshoot the valley. Too small and it takes forever.
That trade-off *is* the learning rate.

---

## What's inside

`gradient_descent.py` runs two demos:

1. **Descend a bowl** — `f(w) = (w - 3)²`.
   The lowest point is at `w = 3`; the algorithm walks there on its own.
   This is the pure intuition — the mountain and the valley.

2. **Fit a line** — learn `y = w·x + b` from noisy data (linear regression).
   Same update rule, now doing real work: the model starts knowing nothing and
   recovers the underlying relationship.

---

## Run it

```bash
pip install -r requirements.txt
python gradient_descent.py
```

You'll get console output for every step, plus two images:

- **`descent_path.png`** — the path walking down the error curve into the valley
- **`loss_curve.png`** — the loss falling epoch by epoch as the model improves

---

## Try this

Open `gradient_descent.py` and change the `learning_rate`:

- Set it to `1.1` → the steps overshoot and the loss **blows up**.
- Set it to `0.001` → it **crawls** and never quite arrives.
- Somewhere in between is the sweet spot.

Feeling it break is the fastest way to understand why the learning rate matters.

---

## Why this matters

A model that "learns" is really just one minimising its error, step by step.
Understanding that one idea changes how you read every AI headline — and it's the
foundation everything else in deep learning is built on.

---

*Part of a series where I break down one AI concept at a time, for people who lead
in tech and finance and want to understand what's actually under the hood.*

**Danish Shabbir** — Test Automation → AI / ML
