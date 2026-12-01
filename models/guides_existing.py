"""How-to guides, keyed by model id. Plain data only."""

GUIDES: dict[str, dict] = {
    # ── Neural networks ────────────────────────────────────────────────────
    "perceptron": {
        "what_for": (
            "You use the perceptron to see the simplest form of learning from mistakes. "
            "A single unit adds up weighted inputs and says yes or no. Each time it is wrong, "
            "it nudges its weights. It shows what one unit can learn and, by contrast, what it cannot."
        ),
        "read_chart": (
            "The x axis is the epoch, meaning one full pass through all 60 training points. "
            "The y axis is accuracy, the share of points the unit labels correctly after that pass "
            "(1 means 100 percent). Look at how quickly the line reaches the top and whether it stays there."
        ),
        "try_this": [
            "Click Default. The line sits at 100 percent from the very first epoch. The two groups of "
            "points on this page are far apart, so one pass is enough to find a dividing line.",
            "Click Slow learner. The first point drops to 95 percent and the line reaches 100 percent "
            "at epoch 2. With tiny steps, the small random starting weights matter more, so the first pass "
            "fixes fewer mistakes.",
            "Set Learning rate to 0.5 and Epochs to 5. Accuracy is still 100 percent at every epoch. "
            "On easy, cleanly separable data, a larger learning rate does not improve the result, "
            "because there is nothing left to fix.",
        ],
        "in_a_study": (
            "Today the perceptron is mostly a teaching and comparison model. It is used to show that a "
            "problem can, or cannot, be solved by drawing one straight dividing line, which is called "
            "linear separability. Researchers report training accuracy and whether the rule converged."
        ),
        "common_mistake": (
            "Reading 100 percent accuracy as proof that the unit is smart. A perceptron can only draw one "
            "straight line, so it fails on problems like exclusive or (XOR), where no single line separates "
            "the two answers."
        ),
    },
    "mlp_backprop": {
        "what_for": (
            "You use this model to see how a network with a hidden layer learns a problem that one unit "
            "cannot solve. Here the problem is exclusive or (XOR): output 1 when exactly one of two inputs "
            "is on. Backpropagation, the rule that passes the error backward to adjust every weight, does the learning."
        ),
        "read_chart": (
            "The x axis is the epoch, one pass through the four XOR examples. The y axis is the mean squared "
            "error loss, the average squared gap between the network's answer and the right answer. "
            "A loss of 0.25 means the network answers about 0.5 every time; look for the line to drop well below that."
        ),
        "try_this": [
            "Click Default (H=4). The loss only falls from about 0.25 to about 0.21 in 2000 epochs, and the "
            "caption reports 75 percent accuracy. At this learning rate the network has not yet solved XOR.",
            "Keep 4 hidden units and set Learning rate to 1.0. Now the loss falls close to zero and the caption "
            "reports 100 percent. Bigger steps let the network escape the flat start within the time allowed.",
            "Click Small network (H=2), then set Learning rate to 1.0 and Epochs to 5000. The loss sits flat at "
            "0.25 for several hundred epochs, then drops sharply toward zero. Two hidden units are enough for XOR, "
            "but the network can stay stuck on a plateau for a long time.",
        ],
        "in_a_study": (
            "Networks trained by backpropagation are fitted to stimulus and response data, or trained on a task "
            "and then compared with brain recordings. Researchers usually report the final loss or accuracy, "
            "the learning curve, and what the hidden units ended up representing."
        ),
        "common_mistake": (
            "Concluding a network cannot learn a task because the loss is flat. A long plateau often means "
            "the learning rate is too small or training is too short, as the default setting on this page shows."
        ),
    },
    "hopfield_network": {
        "what_for": (
            "You use the Hopfield network to see how memory can be stored in connection strengths and recalled "
            "from a partial or noisy cue. This is called associative memory. It also shows that a network can "
            "only hold a limited number of patterns before recall breaks down."
        ),
        "read_chart": (
            "The x axis is the update step; in each step all 25 units update once. The y axis is the overlap "
            "with pattern 0, the stored pattern you are trying to recall. An overlap of 1 means perfect recall; "
            "near 0 means the state has nothing in common with it. Look at where the line ends."
        ),
        "try_this": [
            "Click Default (3 patterns). The line starts at 0.6, because 20 percent of units were flipped, and "
            "jumps to 1 after one step. The network cleaned up the noisy cue and recalled pattern 0 exactly.",
            "Keep 3 patterns and set Noise fraction to 0.3. The line now ends near 0.36 instead of 1. The cue was "
            "too damaged, and the network settled into a different stable state, not the stored memory.",
            "With Noise fraction still at 0.3, set Stored patterns to 1. The line goes back to 1. With only one "
            "memory, there is nothing for the cue to be confused with, so recall succeeds.",
        ],
        "in_a_study": (
            "Hopfield networks are used as models of memory recall and pattern completion, for example in "
            "the hippocampus. Researchers report storage capacity, meaning how many patterns can be recalled "
            "per unit, and how much noise a cue can carry before recall fails."
        ),
        "common_mistake": (
            "Assuming more stored patterns always fail at the same noise level. With only 25 units, as here, "
            "results depend on the exact random patterns, so check several settings before drawing a capacity limit."
        ),
    },
    "rate_network": {
        "what_for": (
            "You use a firing-rate network to describe how average activity, not single spikes, flows between "
            "connected units. Each unit's rate, meaning how active it is, moves toward a squashed version of its "
            "total input. It helps you see how inputs, connection weights and speed of response shape activity over time."
        ),
        "read_chart": (
            "The x axis is time in milliseconds. The y axis is firing rate, scaled from 0 to 1. Each line is one "
            "of the 5 units; only Unit 1 receives the external input. Look at the level each line settles at and "
            "how fast it gets there."
        ),
        "try_this": [
            "Click Default. Unit 1 climbs to about 0.72 while the other units settle near 0.5. A unit with almost "
            "no input sits halfway, and the extra input pushes Unit 1 higher.",
            "Set Time constant to 50. The lines end at the same levels, but they take about five times longer "
            "to get there. The time constant sets speed, not the final value.",
            "Set External input to 5. Unit 1 rises close to 1, but the other units barely move. In this page's "
            "network the connections between units are weak, so Unit 1 hardly drives the others.",
        ],
        "in_a_study": (
            "Rate networks are used to model working memory, decision making and the activity of brain areas "
            "recorded with many electrodes. Researchers fit or tune the connection weights and time constant, "
            "and report stable activity levels and how fast activity changes."
        ),
        "common_mistake": (
            "Treating rate as a count of real spikes. A rate model describes average activity, so it cannot "
            "tell you about spike timing."
        ),
    },
    # ── Dynamical systems ───────────────────────────────────────────────────
    "hodgkin_huxley": {
        "what_for": (
            "You use the Hodgkin-Huxley model to see how a nerve cell makes a spike, a brief voltage pulse also "
            "called an action potential. Sodium channels open fast and push the voltage up; potassium channels "
            "open more slowly and pull it back down. It links ion channels to the shape and rate of spikes."
        ),
        "read_chart": (
            "The x axis is time in milliseconds, 100 ms in total. The y axis is membrane potential, the voltage "
            "across the cell's membrane, in millivolts. Each tall narrow peak is one spike. Count the peaks and "
            "look at their height and spacing."
        ),
        "try_this": [
            "Click Default (I=10). You see 7 spikes, each peaking near +40 mV and dipping to about -75 mV "
            "afterwards. A steady current makes the cell fire again and again.",
            "Click Sub-threshold (I=4). Despite its name, you see one spike at the start, then the voltage "
            "settles with no more firing. Now set Injected current to 0: the line stays flat at -65 mV.",
            "Click Default (I=10) and set Max Na conductance to 50. Only one spike appears and it peaks lower, "
            "near +20 mV. With fewer sodium channels, the cell cannot keep firing.",
        ],
        "in_a_study": (
            "The model is fitted to voltage recordings from real neurons, often with drugs that block one "
            "channel type. Researchers report the maximum conductances, meaning how many channels of each type "
            "are open at most, and the firing threshold and spike shape they produce."
        ),
        "common_mistake": (
            "Using the original squid parameters for a mammal neuron. The equations are general, but the "
            "numbers describe the squid giant axon and must be refitted for other cells."
        ),
    },
    "lif_neuron": {
        "what_for": (
            "You use the leaky integrate-and-fire neuron as the simplest spiking cell. The voltage climbs as "
            "input current adds charge and leaks back toward rest. When it reaches a threshold, the model counts "
            "a spike and resets. It shows how input strength sets the firing rate."
        ),
        "read_chart": (
            "The x axis is time in milliseconds, 500 ms in total. The y axis is membrane potential in millivolts. "
            "The spike itself is not drawn: each sudden drop from the threshold to -75 mV marks one spike. "
            "Count the drops to judge the firing rate."
        ),
        "try_this": [
            "Click Default (I=20). You see a sawtooth: the voltage rises toward -55 mV, drops to -75 mV, and repeats. "
            "The caption reports 15 spikes, which is 30 per second.",
            "Click Sub-threshold (I=10). The voltage rises to -60 mV and flattens there, below the -55 mV threshold, "
            "so no spike occurs. Now set Spike threshold to -62: the line becomes a sawtooth with 12 spikes.",
            "Click High rate (I=40). The drops come much closer together, 42 spikes in all. Back at Default (I=20), "
            "set Membrane time constant to 5 and you get 62 spikes, because the voltage climbs faster.",
        ],
        "in_a_study": (
            "Integrate-and-fire neurons are the building blocks of large spiking network simulations and are fitted "
            "to recorded spike trains. Researchers report the membrane time constant, the threshold, and the "
            "input-output curve, meaning firing rate plotted against input current."
        ),
        "common_mistake": (
            "Reading the sawtooth peaks as real spike shapes. The model has no spike shape at all; it only "
            "records the moment the threshold is crossed."
        ),
    },
    "wilson_cowan": {
        "what_for": (
            "You use the Wilson-Cowan model to describe two interacting populations of neurons: an excitatory "
            "group that boosts activity and an inhibitory group that suppresses it. It is used to ask when "
            "such a circuit settles to a steady level and when it can produce rhythms."
        ),
        "read_chart": (
            "The x axis is time in milliseconds. The y axis is population activity, the fraction of the group "
            "that is active, from 0 to 1. The E line is the excitatory group and the I line is the inhibitory group. "
            "Look at whether each line settles and at what level."
        ),
        "try_this": [
            "Click Default (osc.). Despite the name, on this page E climbs to almost 1 within a few milliseconds "
            "and stays flat, and I settles near 0.4. Strong self-excitation drives the excitatory group to its maximum.",
            "Set E→E coupling to 0. E now settles near 0.2 instead of 1. Without excitatory cells exciting each "
            "other, there is no runaway, and activity stays low.",
            "Keep E→E coupling at 0 and move I→E coupling from 0 to 20. E settles near 0.78 at 0 and near 0.1 "
            "at 20. Stronger inhibition onto the excitatory group holds its activity down.",
        ],
        "in_a_study": (
            "The model is used to explain brain rhythms, such as gamma oscillations, and signals like the EEG, "
            "the electrical activity recorded from the scalp. Researchers report the coupling strengths and "
            "whether the circuit sits at a steady state or oscillates, often shown in a phase plane, a plot of E against I."
        ),
        "common_mistake": (
            "Trusting oscillations from a coarse simulation. If the time step is large compared with the time "
            "constant, the computer can produce wiggles the real equations do not have, so recheck with a smaller step."
        ),
    },
    # ── Bayesian ────────────────────────────────────────────────────────────
    "gaussian_inference": {
        "what_for": (
            "You use this model to see how a brain or observer could combine what it expected with what it "
            "just sensed. Both are bell-shaped curves, called Gaussians. Bayes' rule merges them into a new best "
            "guess, weighting each by how reliable it is."
        ),
        "read_chart": (
            "The x axis is the stimulus value, for example a position. The y axis is probability density, how "
            "plausible each value is. Prior is the belief before sensing, Likelihood is what the observation "
            "says, and Posterior is the combined belief. Look at where the Posterior peaks and how narrow it is."
        ),
        "try_this": [
            "Click Default. The Prior peaks at 0, the Likelihood at 3, and the Posterior at 2.4, between them "
            "but closer to the observation. The observation is more reliable here, so it gets more weight.",
            "Click Noisy sensor. The Likelihood becomes wide and flat, and the Posterior moves back to about 0.6, "
            "near the Prior. When the senses are unreliable, you lean on what you expected.",
            "Click Wide prior. The Posterior moves to about 2.8, almost on top of the observation. A vague "
            "expectation carries little weight. Notice the Posterior is always narrower than either input.",
        ],
        "in_a_study": (
            "This model is fitted to perception experiments, for example judging position or duration when "
            "cues are made noisier. Researchers report the prior's mean and width and the sensory noise, "
            "and test whether people weight cues by their reliability."
        ),
        "common_mistake": (
            "Treating the Likelihood as a probability curve over the stimulus that must add up to 1. It says "
            "how well each value explains the one observation; only the Posterior is the new belief."
        ),
    },
    "kalman_filter": {
        "what_for": (
            "You use the Kalman filter to track a hidden quantity that changes over time from noisy measurements. "
            "At each step it predicts, then corrects the prediction by part of the measurement error. "
            "It is a model of how the brain could track a moving target or a changing world."
        ),
        "read_chart": (
            "The x axis is the time step. The y axis is the signal value. True signal is the hidden quantity, "
            "Noisy observations are what is measured, and Kalman estimate is the filter's best guess. "
            "Look at how closely the estimate follows the true signal compared with the observations."
        ),
        "try_this": [
            "Click Default. The Kalman estimate is smoother than the Noisy observations and stays closer to the "
            "True signal. The filter averages out measurement noise.",
            "Click Very noisy obs. The observations scatter much more widely, yet the estimate still follows the "
            "wave. With noisier measurements, the filter trusts each new one less.",
            "Click Default and set Process noise to 0.01. The estimate becomes very smooth, and peaks lower and later "
            "than the true wave. The filter now assumes the signal barely changes, so it reacts too slowly.",
        ],
        "in_a_study": (
            "Kalman filters are fitted to tracking and motor control tasks, and to learning tasks where the "
            "environment drifts. Researchers report the process noise and observation noise, or the Kalman gain, "
            "the fraction of each surprise used to update the estimate, which acts like a learning rate."
        ),
        "common_mistake": (
            "Assuming the filter is optimal no matter what. It is only best when its assumed noise levels "
            "and its model of how the signal changes match reality; wrong assumptions give lagging or jumpy estimates."
        ),
    },
    "predictive_coding": {
        "what_for": (
            "You use this model to explore predictive coding, the idea that higher brain levels send down "
            "predictions and lower levels pass up only the error, the part that was not predicted. "
            "It shows how a prediction catches up with a changing input and how errors spike at surprises."
        ),
        "read_chart": (
            "The x axis is the time step. The y axis is the signal value. Input is the stimulus, which jumps "
            "at steps 33 and 66. Representation is the lower level's estimate, Prediction is the higher level's guess, "
            "and Error is Representation minus Prediction. Watch the Error line after each jump."
        ),
        "try_this": [
            "Click Default. After each jump in the Input, the Error swings away from zero, then shrinks back as "
            "the Prediction catches up. Large errors mark surprises.",
            "Click Slow updates. The Error stays large for a long time; just before step 33 the Prediction is "
            "only about 0.4 while the Representation is near 1. Slow learning means persistent surprise.",
            "Click Fast updates. The Error spikes sharply at each jump, then falls to almost zero well before the "
            "next jump. Fast updates track the input closely but react strongly to every change.",
        ],
        "in_a_study": (
            "Predictive coding is used to explain responses to unexpected events, such as the mismatch "
            "negativity, a brain response to an odd sound in a sequence. Researchers fit update rates, often "
            "framed as precision, meaning how much an error is trusted, and report error size after surprises."
        ),
        "common_mistake": (
            "Reading this page as a full predictive coding network. Here the representation simply follows the "
            "input and the error does not feed back into it, so it shows the idea, not the full theory."
        ),
    },
    "belief_updating": {
        "what_for": (
            "You use this model to see how belief across a few possible explanations shifts with evidence. "
            "On this page there are 3 hidden states, which give a reward 10, 50 and 90 percent of the time. "
            "After each reward or no reward, Bayes' rule updates how likely each state is."
        ),
        "read_chart": (
            "The x axis is the observation number, starting at 0 before any evidence. The y axis is belief "
            "probability, from 0 to 1, and the three lines always add up to 1. Each line is the belief in one state. "
            "Look at which line rises to the top and how quickly."
        ),
        "try_this": [
            "Click Default (N=20). All three lines start at one third. State 2 belief climbs to almost 1 while "
            "the other two fall to near 0, because almost every observation is a reward.",
            "Click Few trials (N=8) and set True state (0/1/2) to 1. At the end State 0 belief is above State 1 "
            "belief. With only 8 observations, an unlucky run of no rewards can favour the wrong state.",
            "Click Many trials (N=40), which resets the true state to 2, then set True state (0/1/2) to 1 again. "
            "State 1 belief now ends close to 1. With more evidence the belief settles on the true state.",
        ],
        "in_a_study": (
            "This kind of model is fitted to choices in learning and inference tasks, to ask whether people update "
            "beliefs as an ideal observer would. Researchers compare the model's beliefs with choices or confidence "
            "reports, and often add a parameter for how strongly people weight each new observation."
        ),
        "common_mistake": (
            "Expecting belief to rise steadily toward the truth. Belief jumps around with chance runs of evidence, "
            "so a single short sequence can point the wrong way."
        ),
    },
    # ── Reinforcement learning ──────────────────────────────────────────────
    "rescorla_wagner_sim": {
        "what_for": (
            "You use the Rescorla-Wagner model to see how an animal or person learns to expect a reward after a cue. "
            "On each trial, expectation moves a fixed fraction of the way toward what happened. The gap between "
            "what happened and what was expected is the prediction error."
        ),
        "read_chart": (
            "The x axis is the trial number. The y axis is associative strength, V, meaning how strongly the cue "
            "predicts reward. The V line is the expectation; the δ line, called delta, is the prediction error on that "
            "trial, positive when reward beats expectation and negative when it falls short."
        ),
        "try_this": [
            "Set Reward probability to 1.0. V climbs smoothly toward 1 and the prediction error shrinks to 0. "
            "When reward always comes, it is soon fully expected and no longer surprising.",
            "Click Default (p=0.7). V rises but keeps wobbling instead of settling, and the error keeps jumping "
            "between positive and negative. With uncertain reward, every trial is a small surprise.",
            "Set Learning rate to 0.5. V now jumps sharply after each trial, reaching close to 1 after a run of "
            "rewards and dropping after a miss. A high learning rate makes expectation chase the latest outcomes.",
        ],
        "in_a_study": (
            "The model is fitted trial by trial to choices, ratings or conditioned responses. The learning rate "
            "is the parameter most often reported, and the prediction error is used as a regressor in brain imaging, "
            "since dopamine neurons fire in a way that resembles it."
        ),
        "common_mistake": (
            "Expecting V to settle exactly on the reward probability. With random rewards and a fixed learning rate, "
            "V keeps fluctuating around it, and more so when the learning rate is high."
        ),
    },
    "td_learning": {
        "what_for": (
            "You use temporal difference learning to see how value spreads back from a reward to the steps that "
            "lead to it. Here an agent walks a chain of states toward a reward at the end. Each state's value is "
            "nudged toward the next state's value plus any reward."
        ),
        "read_chart": (
            "The x axis is the episode, one walk from start to reward. The y axis is V(s), the learned value of a "
            "state, meaning how much future reward it predicts. V(s3) is the state just before the reward and V(s0) "
            "is the start. Look at the order in which the lines rise and where they level off."
        ),
        "try_this": [
            "Click Default (γ=0.9). V(s3) rises first, then V(s2), V(s1) and V(s0), one episode apart. They level "
            "off at about 1, 0.9, 0.81 and 0.73. Value spreads backward and shrinks with distance from the reward.",
            "Set Discount factor to 0.6. The lines end much further apart, with V(s0) near 0.22. A lower discount "
            "factor means future reward counts for less. At 1.0, all four lines end at 1.",
            "Set Episodes to 10. The lines have not levelled off: V(s3) is about 0.65 and V(s0) is barely above 0. "
            "It takes many repetitions for value to travel back to the start.",
        ],
        "in_a_study": (
            "Temporal difference learning is used to explain dopamine responses, which shift from the reward to "
            "the earliest cue that predicts it. Researchers fit the learning rate and discount factor to choices "
            "and use the temporal difference error as a regressor for brain signals."
        ),
        "common_mistake": (
            "Reading a low value as a bad state. With discounting, a state far from reward has low value simply "
            "because the reward is far away, even if it is certain to come."
        ),
    },
    "actor_critic": {
        "what_for": (
            "You use the actor-critic model to see how learning what to do can be split from learning what to expect. "
            "The critic learns the value of each state. The actor learns which action to take, guided by the critic's "
            "prediction errors. It is often linked to two parts of the striatum, a deep brain structure."
        ),
        "read_chart": (
            "The x axis is the episode, one attempt to reach the goal. The y axis is the probability that the agent "
            "chooses to move right, the correct action, in the first state. It starts at 0.5, a coin flip. "
            "Look at how far and how fast the line climbs."
        ),
        "try_this": [
            "Click Default. The line climbs from 0.5 to about 0.77 over 300 episodes. The actor slowly learns that "
            "moving right leads toward reward.",
            "Click Slow actor, then Fast actor. With Slow actor the line barely leaves 0.5; with Fast actor it reaches "
            "about 0.89. The actor learning rate sets how quickly preferences change.",
            "Click Default and set Discount factor to 1.0. The line ends lower, near 0.62. Without discounting, "
            "standing still costs nothing, so the critic gives no signal against it.",
        ],
        "in_a_study": (
            "Actor-critic models are fitted to choices in reward learning tasks and compared with activity in the "
            "dorsal and ventral striatum. Researchers report the actor and critic learning rates, and sometimes "
            "a choice randomness parameter."
        ),
        "common_mistake": (
            "Judging the model from one run. Choices are random, so the curve depends on luck; average over many "
            "runs before comparing settings."
        ),
    },
    "multi_armed_bandit": {
        "what_for": (
            "You use the multi-armed bandit to study the trade-off between exploring, trying options to learn about them, "
            "and exploiting, picking the one that looks best. Each arm is like a slot machine with its own chance of "
            "paying out. Two strategies are compared: epsilon-greedy and UCB1."
        ),
        "read_chart": (
            "The x axis is the trial number. The y axis is cumulative regret, the total reward lost so far by not "
            "picking the best arm every time. Each line is one strategy. A line that flattens means the strategy has "
            "found the best arm; a steady climb means it keeps paying for its choices."
        ),
        "try_this": [
            "Click Default (ε=0.1), which sets Exploration rate to 0.1. The epsilon-greedy line ends near 20 and "
            "the UCB1 line near 55. In this run, picking a "
            "random arm 10 percent of the time lost less than UCB1's systematic trying.",
            "Set Exploration rate to 0.4. The epsilon-greedy line now climbs steeply and ends above UCB1. Exploring "
            "40 percent of the time keeps paying for arms you already know are worse.",
            "Set Exploration rate back to 0.1 and Number of arms to 2. Now the UCB1 line ends lower than "
            "epsilon-greedy. Which strategy wins depends on the problem.",
        ],
        "in_a_study": (
            "Bandit tasks are used to measure how people and animals balance exploring and exploiting. Models are "
            "fitted to choices, and researchers report the learning rate, choice randomness, and sometimes a bonus "
            "for uncertain options, which plays the role of UCB1's exploration bonus."
        ),
        "common_mistake": (
            "Trusting one run. This page shows a single random run; with low exploration, other runs can lock onto "
            "a poor arm and lose far more, so average over many runs before comparing strategies."
        ),
    },
}
