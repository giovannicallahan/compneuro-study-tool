# CompNeuro Study Tool

An interactive educational web application for learning **computational modeling techniques
in cognitive science and neuroscience**. Built with Dash (Plotly) and pure Python/NumPy simulations.

---

## Prerequisites

- Python 3.10 or later
- pip

---

## Installation

```bash
cd compneuro-study-tool
pip install -r requirements.txt
```

---

## Running the app

```bash
python app.py
```

Then open **http://localhost:8050** in your browser.

---

## Curriculum overview

The tool is structured as four independent modules, each accessible from the sidebar:

### 🧠 Neural Networks (`/neural-networks`)
| Sub-topic | Model | Key concept |
|---|---|---|
| Perceptron | Rosenblatt perceptron | Supervised learning, decision boundary |
| MLP / Backprop | 2-layer MLP | Chain rule, hidden representations, XOR |
| Hopfield Network | Hopfield (1982) | Associative memory, Lyapunov energy |
| Rate-Coded Network | Firing-rate ODE | E-I dynamics, attractors, oscillations |

### ⚡ Dynamical Systems (`/dynamical-systems`)
| Sub-topic | Model | Key concept |
|---|---|---|
| Hodgkin-Huxley | HH (1952) | Action potential, ion channels |
| Integrate-and-Fire | LIF | Threshold integration, spike trains |
| Wilson-Cowan | WC (1972) | Population dynamics, phase portraits |

### 🎲 Bayesian Models (`/bayesian`)
| Sub-topic | Model | Key concept |
|---|---|---|
| Gaussian Inference | Bayesian update | Prior × likelihood → posterior |
| Kalman Filter | Kalman (1960) | Recursive state tracking |
| Predictive Coding | Rao & Ballard (1999) | Hierarchical inference, prediction errors |
| Belief Updating | Discrete Bayes | Categorical state inference |

### 🏆 Reinforcement Learning (`/reinforcement-learning`)
| Sub-topic | Model | Key concept |
|---|---|---|
| Rescorla-Wagner | RW (1972) | Classical conditioning, prediction errors |
| TD Learning | TD(0) | Temporal credit assignment, value function |
| Actor-Critic | A-C | Separate policy and value learning |
| Multi-Armed Bandit | ε-greedy / UCB1 | Exploration-exploitation trade-off |

**Suggested learning order:** Neural Networks → Dynamical Systems → Bayesian → RL

---

## How to use the tool

### Parameter sliders
Every sub-topic has a **Parameters** panel on the left. Move any slider and the
simulation chart on the right updates instantly — no button press required.

### Live code editor
Most sub-topics include a Python code editor (Monaco/Ace) pre-loaded with a working
example. You can:
- Read and understand the example as-is
- Modify values, add print statements, or rewrite sections
- Click **▶ Run** to execute the code (NumPy, SciPy, and Plotly are pre-imported)
- Output (stdout or error traceback) appears in the dark panel below the editor

### Progressive hints & exercises
Each sub-topic includes at least one practice exercise:
1. Read the problem description
2. Try to solve it in the live editor
3. Click **💡 Get a Hint** to reveal one hint at a time
4. Click **👁 Show Solution** when ready to compare your answer

### References
Each module ends with a **Key References** card linking directly to seminal papers.

---

## Notes on this tool

- All simulations run on CPU in pure Python/NumPy — no GPU or external ML frameworks required.
- The live code editor executes real Python using `exec()` in a restricted namespace
  (NumPy, SciPy, and Plotly are available; `os`, `sys`, and `subprocess` are not).
- This is an educational tool. Models are simplified for clarity; production research
  code would add stochastic noise, parameter fitting, and more rigorous validation.

---

## Citing this tool

If you use this tool in a course or workshop, please acknowledge it as:

> CompNeuro Study Tool (2024). Interactive computational neuroscience curriculum. Available at [local installation].

---

## License

MIT License — free for educational and research use.
