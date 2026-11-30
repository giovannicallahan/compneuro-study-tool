"""
Neural Networks module — content text.

Intro paragraphs and explanation text for each sub-topic.
Also contains exercise definitions and seminal paper references.
"""

MODULE_INTRO = """
Neural network models in cognitive neuroscience describe how populations of neurons
collectively compute, store, and transform information. From simple threshold units
to recurrent attractor networks, these models have shaped our understanding of
learning, memory, perception, and decision-making.

This module covers four foundational model families: the **Perceptron** (the basis of
supervised learning), the **Multilayer Perceptron** trained with backpropagation (the
origin of modern deep learning), **Hopfield Networks** (content-addressable memory),
and **Rate-Coded Networks** (continuous population dynamics).
"""

PERCEPTRON_TEXT = """
The perceptron, introduced by Frank Rosenblatt in 1958, is the simplest model of a
biological neuron as a classifier. An input vector **x** is weighted, summed, and
passed through a threshold: the unit fires (output = 1) if the weighted sum exceeds
zero.

**Learning rule:** \\\\( w \\\\leftarrow w + \\\\alpha (y - \\\\hat{y}) x \\\\)

where \\\\( \\\\alpha \\\\) is the learning rate, \\\\( y \\\\) is the true label, and
\\\\( \\\\hat{y} \\\\) is the predicted label. The rule is equivalent to gradient descent
on the number of misclassified points.

**Biological motivation:** Hebbian learning — "neurons that fire together, wire
together" — is a synaptic plasticity rule with a similar structure. The perceptron
update is a supervised, error-driven extension of this idea.

**When to use it:** Linearly separable classification problems; as a building block
for understanding multilayer networks; as a minimal model of synaptic plasticity in
conditioning paradigms.

**Key limitation:** Cannot solve non-linearly separable problems (e.g., XOR). This
limitation, famously highlighted by Minsky & Papert (1969), motivated the development
of multilayer networks.
"""

MLP_TEXT = """
A Multilayer Perceptron (MLP) adds one or more hidden layers between input and output,
enabling non-linear classification and function approximation. The key innovation is
the **backpropagation** algorithm (Rumelhart, Hinton & Williams, 1986), which uses the
chain rule to compute exact gradients of the loss with respect to all weights.

**Forward pass:** \\\\( a^{(l)} = f(W^{(l)} a^{(l-1)} + b^{(l)}) \\\\)

**Loss:** \\\\( \\\\mathcal{L} = \\\\frac{1}{N}\\\\sum (y - \\\\hat{y})^2 \\\\)

**Backprop update:** \\\\( W \\\\leftarrow W - \\\\alpha \\\\nabla_W \\\\mathcal{L} \\\\)

**Biological context:** The XOR problem below demonstrates why single-layer networks
fail and why hidden representations matter. In cognitive neuroscience, MLPs model the
hierarchy of cortical processing (V1 → V2 → IT for visual recognition).

**Common pitfalls:** Vanishing gradients with deep networks; overfitting small
datasets; sensitivity to learning rate.
"""

HOPFIELD_TEXT = """
Hopfield networks (Hopfield, 1982) are recurrent neural networks that function as
**content-addressable memories** — partial or noisy inputs are completed to stored
patterns through iterative updates, analogous to pattern completion in hippocampus.

**Weight matrix:** \\\\( W = \\\\frac{1}{N} \\\\sum_\\\\mu \\\\xi^\\\\mu (\\\\xi^\\\\mu)^T \\\\),
\\\\( W_{ii} = 0 \\\\)

**Asynchronous update:** \\\\( s_i \\\\leftarrow \\\\text{sign}(\\\\sum_j W_{ij} s_j) \\\\)

The network is guaranteed to converge because the update rule monotonically decreases
a Lyapunov energy function: \\\\( E = -\\\\frac{1}{2} s^T W s \\\\).

**Capacity:** A Hopfield network of *N* units can store approximately
\\\\( 0.14 N \\\\) patterns before retrieval breaks down.

**Biological relevance:** Models hippocampal pattern completion; each stored pattern
corresponds to an attractor state of the network dynamics.
"""

RATE_NETWORK_TEXT = """
Rate-coded networks model populations of neurons by their firing rates rather than
individual spikes. The dynamics of a population are described by a differential
equation:

\\\\( \\\\tau \\\\frac{dr}{dt} = -r + f(Wr + I_{\\\\text{ext}}) \\\\)

where \\\\( r \\\\) is the vector of firing rates, \\\\( W \\\\) the recurrent weight
matrix, \\\\( I_{\\\\text{ext}} \\\\) external input, and \\\\( f \\\\) a sigmoidal
nonlinearity (commonly \\\\( f(x) = 1/(1 + e^{-x}) \\\\)).

**Key phenomena:** Depending on W, the network can exhibit:
- **Fixed-point attractor** (working memory, decision states)
- **Oscillations** (rhythm generation, gamma oscillations)
- **Chaos** (complex dynamics in large random networks)

**When to use it:** Modelling cortical populations, E-I balance, working memory
maintenance, and decision dynamics without the complexity of spiking models.
"""

REFERENCES = [
    {
        "authors": "Rosenblatt, F.",
        "year": 1958,
        "title": "The perceptron: A probabilistic model for information storage and organization in the brain",
        "journal": "Psychological Review",
        "url": "https://doi.org/10.1037/h0042519",
    },
    {
        "authors": "Rumelhart, D. E., Hinton, G. E., & Williams, R. J.",
        "year": 1986,
        "title": "Learning representations by back-propagating errors",
        "journal": "Nature",
        "url": "https://doi.org/10.1038/323533a0",
    },
    {
        "authors": "Hopfield, J. J.",
        "year": 1982,
        "title": "Neural networks and physical systems with emergent collective computational abilities",
        "journal": "PNAS",
        "url": "https://doi.org/10.1073/pnas.79.8.2554",
    },
    {
        "authors": "Wilson, H. R., & Cowan, J. D.",
        "year": 1972,
        "title": "Excitatory and inhibitory interactions in localized populations of model neurons",
        "journal": "Biophysical Journal",
        "url": "https://doi.org/10.1016/S0006-3495(72)86068-5",
    },
    {
        "authors": "Dayan, P., & Abbott, L. F.",
        "year": 2001,
        "title": "Theoretical Neuroscience: Computational and Mathematical Modeling of Neural Systems",
        "journal": "MIT Press",
        "url": "https://mitpress.mit.edu/9780262541275/",
    },
]
