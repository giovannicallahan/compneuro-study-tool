"""Application-level configuration constants."""

PORT = 8050
DEBUG = True
APP_TITLE = "CompNeuro Study Tool"
APP_SUBTITLE = "An interactive curriculum for computational cognitive neuroscience"

# Dash Bootstrap Components theme
THEME = "FLATLY"

# MathJax CDN for LaTeX equation rendering
MATHJAX_CDN = (
    "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
)

# Module routes
ROUTES = {
    "/neural-networks": "Neural Networks",
    "/dynamical-systems": "Dynamical Systems",
    "/bayesian": "Bayesian Models",
    "/reinforcement-learning": "Reinforcement Learning",
    "/information-theory": "Information Theory",
    "/cognitive-models": "Cognitive Models",
}

MODULE_DESCRIPTIONS = {
    "/neural-networks": (
        "Explore perceptron learning, multilayer networks, Hopfield associative "
        "memory, firing-rate population dynamics, CNNs, RNNs, SNNs, RBMs, "
        "attractor networks, and reservoir computing."
    ),
    "/dynamical-systems": (
        "Simulate biophysically detailed neurons — Hodgkin-Huxley, integrate-and-fire, "
        "Wilson-Cowan oscillators, FitzHugh-Nagumo, Morris-Lecar, Kuramoto "
        "synchrony, neural mass models, and bifurcation analysis."
    ),
    "/bayesian": (
        "Learn perception as inference, Kalman filtering, predictive coding, "
        "discrete belief updating, drift-diffusion models, hidden Markov models, "
        "Gaussian processes, particle filters, and hierarchical Bayesian models."
    ),
    "/reinforcement-learning": (
        "Model reward learning with Rescorla-Wagner, TD learning, actor-critic, "
        "bandit exploration strategies, Q-learning, SARSA, successor representations, "
        "and dopamine/reward prediction error."
    ),
    "/information-theory": (
        "Understand information-theoretic foundations of neural coding — entropy, "
        "mutual information, Fisher information, efficient coding, neural noise, "
        "channel capacity, and sparse coding."
    ),
    "/cognitive-models": (
        "Simulate cognitive processes with signal detection theory, drift-diffusion "
        "models, working memory, the LATER model, spotlight attention, and the "
        "ACT-R cognitive architecture."
    ),
}

MODULE_SUBTOPICS = {
    "/neural-networks": [
        "Perceptron", "MLP / Backprop", "Hopfield Network", "Rate-Coded Network",
        "CNN", "RNN / LSTM", "Spiking Neural Network", "Boltzmann Machine",
        "Continuous Attractor", "Liquid State Machine",
    ],
    "/dynamical-systems": [
        "Hodgkin-Huxley", "Integrate-and-Fire", "Wilson-Cowan",
        "FitzHugh-Nagumo", "Morris-Lecar", "Kuramoto Oscillators",
        "Neural Mass Model", "Bifurcation Analysis",
    ],
    "/bayesian": [
        "Gaussian Inference", "Kalman Filter", "Predictive Coding", "Belief Updating",
        "Drift-Diffusion Model", "Hidden Markov Model", "Gaussian Process",
        "Particle Filter", "Hierarchical Bayesian",
    ],
    "/reinforcement-learning": [
        "Rescorla-Wagner", "TD Learning", "Actor-Critic", "Bandit",
        "Q-Learning", "SARSA", "Successor Representation", "Dopamine / RPE",
    ],
    "/information-theory": [
        "Entropy & Mutual Information", "Fisher Information", "Efficient Coding",
        "Neural Noise & SDT", "Channel Capacity", "Sparse Coding",
    ],
    "/cognitive-models": [
        "Signal Detection Theory", "Drift-Diffusion Model", "Working Memory",
        "LATER Model", "Spotlight Attention", "ACT-R Architecture",
    ],
}
