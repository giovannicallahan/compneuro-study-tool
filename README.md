# CompNeuro Study Tool

A study guide to **44 computational models of mind and brain**. Each model has its own page
with an interactive simulation, so you can change a parameter and watch what the model predicts.
It is written for people who are new to modeling and stays useful as a reference afterward.

- **Live app:** https://compneuro-study-tool.onrender.com (free hosting; the first load can take up to 30 seconds)
- **Short link:** https://giovannicallahan.github.io/compneuro
- **Author:** Giovanni Callahan, Arizona State University

## What each model page contains

1. The question the model answers, in plain language, with an everyday example.
2. An interactive chart with sliders and named presets. The chart redraws as you move a slider.
3. A short guide to using the model.
4. The equation, built up one step at a time.
5. The model's assumptions.
6. Check-yourself questions with answers.
7. Notes for advanced readers (the Advanced view opens these).
8. References to the primary sources.

The Beginner and Advanced switch, and light and dark mode, are in the sidebar. The 17 curve
models also have a 3D view, which draws the curve across the full range of one parameter.

## Models

| Family | Models | Names |
|---|---|---|
| Perception and psychophysics | 5 | Psychometric Function, Signal Detection Theory (2-AFC), Weber-Fechner Law, Stevens' Power Law, Signal Detection Theory (Yes/No Task) |
| Decision and choice | 4 | Softmax (Luce) Choice Rule, Hyperbolic Delay Discounting, Exponential Delay Discounting, Prospect Theory Value Function |
| Response time and effort | 6 | Hick-Hyman Law, Fitts' Law, Speed-Accuracy Tradeoff Function, Effort Discounting (parabolic), LATER Model of Reaction Time, Linear Ballistic Accumulator |
| Learning and memory | 4 | Rescorla-Wagner Learning, Ebbinghaus Savings Function, Power Law of Practice, Mixture Model of Visual Working Memory |
| Drift-diffusion model | 4 | Drift-Diffusion Model - Accuracy, Drift-Diffusion Model - Mean RT, Drift-Diffusion Model (Trial-by-Trial Simulation), Leaky Competing Accumulator |
| Neural networks | 4 | Perceptron, Multilayer Perceptron (Backpropagation), Hopfield Network, Rate-Coded Network |
| Dynamical systems | 6 | Hodgkin-Huxley Neuron, Leaky Integrate-and-Fire Neuron, Wilson-Cowan Oscillator, FitzHugh-Nagumo Neuron, Kuramoto Model of Coupled Oscillators, Izhikevich Spiking Neuron |
| Bayesian models | 6 | Gaussian Bayesian Inference, Kalman Filter, Predictive Coding, Discrete Belief Updating, Bayesian Cue Combination, Hidden Markov Model (Two States, Forward Filtering) |
| Reinforcement learning | 5 | Rescorla-Wagner (Simulation), TD(0) Learning, Actor-Critic, Multi-Armed Bandit, Q-Learning with Softmax Choice |

Seventeen of these are the curve models in [CogViz Research Studio](https://giovannicallahan.github.io/cogviz),
a study-planning app. They use the same formulas and parameters as CogViz, and CogViz links to
each one at `/model/<id>` so a researcher can learn a model before choosing it.

## Run it locally

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8050.

To run the tests:

```bash
pip install pytest
pytest
```

1,545 tests cover the model records, simulations, guides, the 3D view and the level switch.

The simulations are plain Python with NumPy and SciPy. The interface is built with Dash (Plotly).

### Settings

Environment variables:

- `PORT`: port to serve on (default 8050).
- `COMPNEURO_DEBUG=1`: Dash debug tools. Never set this on a public host.
- `COMPNEURO_RATE_LIMIT`: chart requests allowed per visitor address per minute (default 600).

## Hosting

`render.yaml` deploys the app on Render's free plan with gunicorn (the same command is in
`Procfile`). The free plan puts the app to sleep after 15 minutes without a visit, so
`.github/workflows/keep-awake.yml` visits it every 10 minutes.

## Safety limits

The app has no accounts, stores nothing and runs no visitor code. To keep one visitor or one
script from overwhelming it:

- every slider value is checked on the server and pulled back inside the slider's range before a
  simulation runs (`clean_params` in `models/registry.py`);
- each visitor address is limited to 600 chart requests a minute (about 50 page loads), and
  request bodies to 64 KB
  (`security.py`);
- gunicorn stops a request after 30 seconds and restarts each worker after about 2,000 requests;
- every response carries security headers, including a content security policy (`app.py`).

These stop a single script. A flood from many addresses at once is handled by the host's network.

## Project layout

```
app.py                       Dash app, home page, routing (/model/<id>)
models/registry.py           one record per model; the single source for every page
models/generic_layout.py     the page template
models/generic_callbacks.py  one set of callbacks for all models
models/cogviz_models.py      the 17 models shared with CogViz
models/existing_models.py    the original 15 simulation models
models/batch*_models.py      12 models added later
models/guides_*.py           "How to use this model" text
models/down_effects.py       "when you lower it" captions
models/surface_view.py       3D view
components/, assets/         sidebar, panels, styles
tests/                       pytest suite
DIRECTION.md, STATUS.md      design direction and build log
```

To add a model, add a record to the registry (see `models/batch2_models.py` for a
template); no page or callback code is needed.

## Limits

This is a teaching tool. The models are simplified so that each idea is visible, and the tool
does not fit models to data. Check any claim against the cited source before relying on it.

## How it was built

I built this tool with AI coding assistance (IBM Bob and Claude). I set the requirements and
reviewed the result. The text on each page was checked against the simulation it describes.

## Citing

> Callahan, G. (2026). *CompNeuro Study Tool* [Computer software]. https://github.com/giovannicallahan/compneuro-study-tool

## License

MIT License. Free for educational and research use.
