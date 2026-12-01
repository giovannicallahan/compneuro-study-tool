"""How-to guides, keyed by model id. Plain data only."""

GUIDES: dict[str, dict] = {
    "psychometric": {
        "what_for": (
            "You use this model to find out how strong a stimulus must be before a person "
            "reliably notices it or tells two things apart. It turns a list of right and wrong "
            "answers into two numbers: the threshold (the level where performance is halfway "
            "up) and the spread (how gradually performance improves)."
        ),
        "read_chart": (
            "The x axis is stimulus intensity and the y axis is the chance of a correct answer. "
            "The single S-shaped line starts at the guess rate on the left and levels off just "
            "below 100% on the right. Look at three things: where the middle of the rise sits on the "
            "x axis (the threshold), how wide the rise is (the spread), and the floor and ceiling "
            "of the curve."
        ),
        "try_this": [
            "Click the Yes/No task preset. The bottom of the curve drops from 50% to 0%. In a "
            "yes/no detection task the curve shows how often the person says yes, I noticed it, "
            "and with no false alarms that starts at 0 for very weak stimuli. At the threshold of "
            "5 the value falls from about 74% to about 49%.",
            "Click Broad spread. The x axis widens from -5 to 15 out to about -19 to 29 so the whole "
            "rise still fits. The same rise from guessing to near-perfect now "
            "takes a much wider range of intensities, which means a less sharp observer.",
            "Click 2-AFC default, then drag Lapse rate up to 0.1. The top of the curve drops from "
            "98% to 90%. A lapse is a trial where the person was not paying attention, so even very "
            "strong stimuli are sometimes missed.",
        ],
        "in_a_study": (
            "You need a detection or discrimination task run at several stimulus levels, often "
            "with the method of constant stimuli (a fixed set of levels in random order). On each "
            "trial you record the level and whether the answer was correct. You fit the curve to "
            "the proportion correct at each level, and the threshold is the number you usually "
            "report, sometimes with the spread."
        ),
        "common_mistake": (
            "Fixing the lapse rate at zero when the participant does make occasional careless "
            "errors. The fit then flattens the whole curve to reach those errors, which biases "
            "both the threshold and the spread."
        ),
    },
    "sdt_2afc": {
        "what_for": (
            "You use this model to measure how well a person can pick out a signal from noise, "
            "measured as one sensitivity number. In a two-alternative forced choice task (two "
            "options, pick the one with the signal) it predicts the percent correct from that "
            "number, assuming the person has no preference for one of the two options."
        ),
        "read_chart": (
            "The x axis is signal strength and the y axis is the chance of a correct answer in a "
            "two-alternative forced choice task. The line starts at 50% (pure guessing) when the "
            "signal is zero and climbs toward 100%. Look at how fast it climbs: a steeper climb "
            "means higher sensitivity."
        ),
        "try_this": [
            "Click Low sensitivity. The curve rises slowly: about 76% correct at a signal strength "
            "of 5 and still only about 92% at 10. Each unit of signal adds little d-prime (the "
            "distance between signal and noise in units of noise).",
            "Click High sensitivity. The curve shoots up to about 92% correct at a signal strength "
            "of 1 and is essentially at 100% by 2. Small signals are now easy to tell from noise.",
            "Click Default, then drag Sensitivity per unit from 0.5 down to 0.2 and back. Watch "
            "the value at a signal strength of 5 move between about 96% and about 76% correct. "
            "Only the steepness changes; the curve always starts at 50%.",
        ],
        "in_a_study": (
            "You need a two-alternative forced choice task, ideally at several signal strengths. "
            "On each trial you record the signal strength and whether the answer was correct. You "
            "convert proportion correct to d-prime, then report d-prime, or here the sensitivity "
            "per unit of signal, which is the slope of d-prime against signal strength."
        ),
        "common_mistake": (
            "Putting forced choice results into the yes/no formula by treating proportion correct "
            "as the hit rate and one minus it as the false alarm rate. That gives twice the z-score "
            "of proportion correct, about 1.4 times too large. For two-alternative forced choice "
            "the correct d-prime is the square root of 2 times the z-score of proportion correct, "
            "as long as the person does not favour one of the two options."
        ),
    },
    "weber_fechner": {
        "what_for": (
            "You use this model to describe how felt intensity grows as physical intensity grows. "
            "It says sensation grows with the logarithm of intensity, so each doubling of the "
            "stimulus adds the same fixed amount of sensation. It is the classic way to link "
            "discrimination thresholds to a sensation scale."
        ),
        "read_chart": (
            "The x axis is physical stimulus intensity and the y axis is perceived magnitude. The "
            "line is flat at zero up to the absolute threshold, then rises steeply and bends over. "
            "Look at how much the line rises over equal ratios of intensity, for example from 10 "
            "to 20 and from 20 to 40."
        ),
        "try_this": [
            "Click Bright light and read the curve at intensities 10, 20 and 40. Sensation is about "
            "23, 30 and 37: each doubling adds the same 6.9 units or so. That equal step per "
            "doubling is the core claim of the law.",
            "Drag Absolute threshold from 1 up to 10. The line now stays flat at zero until an "
            "intensity of 10, and at 100 it reaches only 23.0 instead of 46.1. Anything weaker than "
            "the threshold is not felt at all.",
            "Click Bright light again, then drag Scale from 10 to 20. Every value doubles, so at an "
            "intensity of 100 sensation goes from about 46.1 to about 92.1. Scale stretches the "
            "curve up without changing where it starts.",
        ],
        "in_a_study": (
            "You usually measure the just noticeable difference (the smallest change a person can "
            "detect) at several baseline intensities. If that difference grows in proportion to "
            "the baseline, Weber's law holds. The log law follows only if you also assume, as "
            "Fechner did, that every just noticeable difference adds the same amount of sensation. The number reported is "
            "usually the Weber fraction, the just noticeable difference divided by the baseline."
        ),
        "common_mistake": (
            "Assuming the law holds all the way down to very weak stimuli. Weber's law often breaks "
            "down near the absolute threshold, where the just noticeable difference is larger than "
            "the proportional rule predicts."
        ),
    },
    "stevens_power": {
        "what_for": (
            "You use this model to describe how felt magnitude grows with physical intensity when "
            "people rate stimuli directly with numbers. Its key result is the exponent: below 1 "
            "the sense compresses big intensities, above 1 it exaggerates them. Different senses "
            "have characteristic exponents."
        ),
        "read_chart": (
            "The x axis is physical stimulus intensity and the y axis is perceived magnitude. The "
            "single line bends down (flattens) when the exponent is below 1, is straight when it "
            "equals 1, and bends up when it is above 1. Look at the bend, and at how much the line "
            "rises when intensity doubles."
        ),
        "try_this": [
            "Click Loudness (n=0.67). The curve bends down and reaches about 4.7 at an intensity "
            "of 10. Doubling the stimulus multiplies perceived magnitude by only about 1.59, so big "
            "increases feel smaller than they are. (For loudness, 0.67 is the exponent for sound "
            "pressure.)",
            "Drag Exponent to 1.0. The line becomes straight and reaches 10 at an intensity of 10. "
            "Now doubling the stimulus exactly doubles the sensation.",
            "Click Electric shock (n=3.5). The curve stays near zero, then rockets up to about 316 "
            "at an intensity of 10. Doubling intensity now multiplies the sensation by about 11.3, "
            "an expansive sense.",
        ],
        "in_a_study": (
            "You need a magnitude estimation task: each trial shows one stimulus and the person "
            "gives a number in proportion to how intense it feels. You fit a straight line to the "
            "logarithm of the ratings against the logarithm of intensity. The slope of that line is "
            "the exponent, which is the result you report."
        ),
        "common_mistake": (
            "Treating the exponent as a fixed property of a sense. Estimates shift with the range "
            "of stimuli shown and with how people use numbers, so exponents from different "
            "procedures are not directly comparable."
        ),
    },
    "softmax_choice": {
        "what_for": (
            "You use this model to turn the values of two options into the chance of choosing each "
            "one. It tells you how consistently a person picks the better option, which is captured "
            "by the temperature (how noisy choices are), and whether they lean toward one option "
            "regardless of value."
        ),
        "read_chart": (
            "The x axis is the value of option A minus the value of option B, and the y axis is the "
            "chance of choosing A. The S-shaped line crosses 50% at the indifference point. Look at "
            "how steep the line is around that point: steep means near-deterministic choice, flat "
            "means near-random."
        ),
        "try_this": [
            "With Default, read the line at a value difference of 2: A is chosen about 88% of the "
            "time, and at -2 about 12%. Then click Near-deterministic: at a difference of just 1, A "
            "is chosen about 99% of the time.",
            "Click Near-random. The line is almost flat: at a difference of 2 A is chosen only about "
            "56% of the time, and even at 10 only about 78%. A high temperature means values barely "
            "steer the choice.",
            "Click Default, then drag Indifference point to 3. The line slides right and crosses "
            "50% at 3, so when both options are equal in value A is chosen only about 5% of the "
            "time. This models a bias toward option B.",
        ],
        "in_a_study": (
            "You need a task with repeated choices between options whose values you know or model, "
            "such as gambles or learned rewards. On each trial you record the value difference and "
            "which option was chosen. You fit the temperature (often reported as its inverse, the "
            "inverse temperature) and the indifference point by maximum likelihood."
        ),
        "common_mistake": (
            "Comparing temperatures across studies that put values on different scales. If values "
            "are in cents instead of dollars the fitted temperature changes by the same factor, so "
            "temperature only means something relative to the value scale."
        ),
    },
    "hyperbolic_discount": {
        "what_for": (
            "You use this model to measure how much a person devalues a reward because they have "
            "to wait for it. It gives one number, the discount rate, that summarises impatience. "
            "It is widely used in research on self-control, addiction and economic choice."
        ),
        "read_chart": (
            "The x axis is the delay before the reward arrives, in delay units such as days, and "
            "the y axis is what the reward is worth to the person now. The single line falls "
            "steeply at short delays and then flattens. The delay where value reaches half the "
            "amount equals one divided by the discount rate."
        ),
        "try_this": [
            "With Default (k=0.05), find where the line crosses 50: at a delay of about 20. Click "
            "Patient (k=0.01) and the half-value point moves out to a delay of 100, so the reward "
            "keeps its worth five times longer.",
            "Click Impulsive (k=0.5). Value halves after a delay of only 2 and has dropped to about "
            "9 by a delay of 20. Notice the long flat tail: the model keeps some value even at "
            "long delays.",
            "Click Default, then drag Reward amount from 100 to 200. The y axis numbers double, "
            "but the line still halves at a delay of 20. In this model the amount scales value "
            "without changing the discount rate.",
        ],
        "in_a_study": (
            "You need an intertemporal choice task: on each trial the person chooses between a "
            "smaller sooner reward and a larger later one. You record the amounts, delays and the "
            "choice. You fit the discount rate, usually with a choice rule, and report it, often as "
            "its logarithm because rates are very skewed across people."
        ),
        "common_mistake": (
            "Comparing discount rates measured with different delay units or reward sizes. The rate "
            "depends on whether delay is in days or months, and people usually discount large "
            "rewards less steeply than small ones."
        ),
    },
    "exponential_discount": {
        "what_for": (
            "You use this model as the standard economic account of waiting for a reward: value "
            "shrinks by a constant percentage per unit of delay. Researchers mostly use it as a "
            "baseline to compare against the hyperbolic model, which usually fits human choices "
            "better."
        ),
        "read_chart": (
            "The x axis is the delay before the reward, in delay units such as days, and the y axis "
            "is the reward's value now. The line falls by the same proportion over each equal "
            "stretch of delay. Look at the half-life, the delay at which value halves, which is "
            "about 0.69 divided by the discount rate."
        ),
        "try_this": [
            "With Default (k=0.05), value is about 50 at a delay of 14, about 37 at 20 and less than "
            "1 at 100. Each extra 14 or so units of delay halves what is left, so value drains "
            "away completely.",
            "Click Patient (k=0.01). The half-life stretches to about 69 delay units, and value is "
            "still about 37 at a delay of 100.",
            "Click Impulsive (k=0.5). Value is below 1 by a delay of 10. Compare with the same "
            "preset on the hyperbolic page, which still has about 17 left at a delay of 10.",
        ],
        "in_a_study": (
            "You use the same intertemporal choice data as for hyperbolic discounting: choices "
            "between smaller sooner and larger later rewards, with amounts, delays and the choice "
            "recorded per trial. You fit the discount rate and usually compare the fit against the "
            "hyperbolic model rather than report the rate on its own."
        ),
        "common_mistake": (
            "Comparing a discount rate from this model with one from the hyperbolic model. The two "
            "rates are different quantities, so the same number means a very different amount of "
            "impatience in each model."
        ),
    },
    "prospect_value": {
        "what_for": (
            "You use this model to describe how people value gains and losses measured from a "
            "reference point, such as what they already have. It captures two findings: losses "
            "hurt more than equal gains please (loss aversion), and each extra unit of gain or loss "
            "matters a bit less than the one before."
        ),
        "read_chart": (
            "The x axis is the outcome relative to the reference point, losses on the left and "
            "gains on the right. The y axis is subjective value. The line has a kink at zero and is "
            "steeper on the loss side; it bends down for gains and up for losses. Compare the "
            "height of the line at plus 50 and minus 50."
        ),
        "try_this": [
            "Click Tversky & Kahneman 1992. A gain of 50 is worth about 31 value units while a loss "
            "of 50 is worth about minus 70, 2.25 times bigger. That ratio is the Loss aversion "
            "setting.",
            "Click No loss aversion. The two halves become mirror images: a loss of 50 is now about "
            "minus 31, the same size as the gain. The curves still bend because the curvature "
            "settings are below 1.",
            "Click Linear (expected value), then drag Gain curvature down to 0.5. The gain side "
            "flattens sharply: a gain of 100 is now worth only 10, which models strong diminishing "
            "pleasure from bigger gains.",
        ],
        "in_a_study": (
            "You need choices between gambles, including mixed gambles that can win or lose, with "
            "the outcome amounts, probabilities and the choice recorded on each trial. The value "
            "function is fitted together with a probability weighting function and a choice rule. "
            "Loss aversion is the parameter most often reported."
        ),
        "common_mistake": (
            "Reading loss aversion alone as how many times worse losses feel. When gain and loss "
            "curvature differ, the ratio changes with outcome size, and curvature and loss aversion "
            "trade off during fitting, so they are hard to estimate separately."
        ),
    },
    "hick_hyman": {
        "what_for": (
            "You use this model to predict how reaction time grows as the number of possible "
            "choices grows. It says time rises with the information in the choice, measured in "
            "bits (one bit is one halving of the options), not with the raw number of options. "
            "The time per bit is a measure of decision speed."
        ),
        "read_chart": (
            "The x axis is the number of equally likely alternatives and the y axis is reaction "
            "time in milliseconds. The line rises quickly at first and then flattens, because "
            "each extra option adds less information. This page uses the number of alternatives "
            "plus one, so even 1 alternative costs one bit of time."
        ),
        "try_this": [
            "With Default, read the line at 1, 3 and 7 alternatives: about 350, 500 and 650 ms. "
            "Each step doubles the number of alternatives plus one, which adds one bit and so the "
            "same 150 ms.",
            "Click High uncertainty. Time per bit doubles to 300 ms and the line gets much steeper: "
            "about 500 ms at 1 alternative and about 1100 ms at 7.",
            "Click Default, then drag Time per bit to 0. The line goes flat at 200 ms, the Base "
            "time. Raising Base time instead moves the whole line up without changing its shape.",
        ],
        "in_a_study": (
            "You need a choice reaction time task where the set of possible stimuli, each with its "
            "own response, varies in size across blocks. On each trial you record the set size and "
            "the reaction time, usually keeping correct trials. You regress mean reaction time on "
            "bits and report the slope, the time per bit."
        ),
        "common_mistake": (
            "Using the raw count of options when stimuli are not equally likely. The law is about "
            "information, so with unequal probabilities you must compute bits from the "
            "probabilities; also, very compatible or well practised mappings give much flatter "
            "slopes."
        ),
    },
    "fitts_law": {
        "what_for": (
            "You use this model to predict how long a quick aimed movement takes, such as moving a "
            "mouse to a button. Time grows with the index of difficulty, which goes up with "
            "distance and down with target width. It is used to compare input devices, limbs and "
            "patient groups."
        ),
        "read_chart": (
            "The x axis is the distance to the target and the y axis is movement time in "
            "milliseconds, for the target width set on the slider. The line rises quickly and then "
            "flattens because difficulty grows with the logarithm of distance over width. Look at "
            "how the whole line moves when the target width changes."
        ),
        "try_this": [
            "With Default (W=2), a movement to distance 10 takes about 488 ms and to distance 20 "
            "about 620 ms. Click Small target (W=1): distance 10 now takes about 620 ms, the same "
            "as distance 20 before, because halving width equals doubling distance.",
            "Click Large target (W=10). Distance 10 now takes only about 250 ms and the whole line "
            "sits much lower, because wide targets need less precision.",
            "Click Default (W=2), then drag Slope from 150 to 300. The line gets steeper: distance "
            "10 goes from about 488 to about 875 ms. A bigger slope means a slower, less efficient "
            "movement system.",
        ],
        "in_a_study": (
            "You need an aiming task with several combinations of target distance and width, for "
            "example tapping or pointing. On each trial you record distance, width, movement time "
            "and where the movement ended. You regress movement time on the index of difficulty "
            "and report the slope (extra time per bit of difficulty). Many studies also report "
            "throughput, in bits per second: the index of difficulty divided by movement time, "
            "averaged over conditions."
        ),
        "common_mistake": (
            "Using the drawn target width when people miss often or are far more accurate than "
            "needed. The usual fix is an effective width computed from the actual spread of "
            "movement endpoints."
        ),
    },
    "speed_accuracy": {
        "what_for": (
            "You use this model to separate how good the information is from how fast it arrives. "
            "It describes accuracy as a function of how long a person processes before "
            "responding. The ceiling reflects quality of information, while the rate and delay "
            "describe how quickly it builds up."
        ),
        "read_chart": (
            "The x axis is processing time in seconds and the y axis is accuracy in d-prime (the "
            "distance between signal and noise in units of noise). The line is flat at zero until "
            "the intercept delay, then rises and levels off at the asymptotic accuracy. Look at "
            "where it leaves zero, how fast it climbs and where it levels off."
        ),
        "try_this": [
            "With Default, the line stays at zero until 0.3 s, reaches about 1.4 at 0.5 s and about "
            "2.6 at 1 s, then levels off near 3. That flat start is the time before any useful "
            "information arrives.",
            "Click Fast processor, then Slow processor. Fast is already about 2.1 at 0.3 s; Slow is "
            "still near zero at 0.5 s and only about 1.2 at 1 s. Both head for the same ceiling "
            "of 3.",
            "Click Default, then drag Asymptotic accuracy from 3 to 1.5. The line keeps its timing "
            "but levels off at half the height, about 1.3 at 1 s. This is a change in quality, not "
            "speed.",
        ],
        "in_a_study": (
            "You need a response-signal task: a cue tells the person to respond at one of several "
            "set times after the stimulus. On each trial you record the cue time, the response and "
            "the actual response time, then compute d-prime at each lag. You report whether "
            "conditions differ in asymptote, in rate or intercept, or in both."
        ),
        "common_mistake": (
            "Comparing conditions at only one response time or with free reaction times. A pure "
            "difference in asymptote can then look like a difference in speed, which is the "
            "confusion this method exists to avoid."
        ),
    },
    "effort_discount": {
        "what_for": (
            "You use this model to measure how much a person devalues a reward because getting it "
            "takes effort, such as squeezing harder or pressing more keys. It gives an effort "
            "sensitivity number per person, used in research on motivation, fatigue and apathy."
        ),
        "read_chart": (
            "The x axis is effort level and the y axis is the subjective value of the reward. The "
            "line starts at the full reward and falls faster and faster, because the cost grows "
            "with effort squared. Where the line crosses zero, the effort costs as much as the "
            "reward is worth."
        ),
        "try_this": [
            "With Default (k=1), the reward is worth about 75 at effort 5 and exactly 0 at effort "
            "10. Click Low sensitivity (k=0.1): value is still about 98 at effort 5 and 90 at "
            "effort 10.",
            "Click High sensitivity (k=5). Value drops below zero at an effort of about 4.5 and is "
            "about minus 25 at effort 5. A negative value means the person should refuse the "
            "offer.",
            "Click Default (k=1), then drag Reward value from 100 to 200. Value at effort 10 rises "
            "from 0 to 100, and the break-even effort moves off the chart to about 14. A bigger "
            "reward makes more effort worthwhile.",
        ],
        "in_a_study": (
            "You need an effort-based choice task: on each trial the person chooses between an easy "
            "low-reward option and a harder higher-reward option. You record effort level, reward "
            "and choice, with effort scaled to each person's maximum. You fit effort sensitivity "
            "with a choice rule and report it."
        ),
        "common_mistake": (
            "Comparing effort sensitivity across studies that assume different cost shapes, for "
            "example linear, squared or hyperbolic. The number only has meaning within one "
            "functional form, so check which shape fits your data first."
        ),
    },
    "rescorla_wagner": {
        "what_for": (
            "You use this model to describe how an association between a cue and an outcome is "
            "learned trial by trial. On each trial the association moves a fixed fraction of the "
            "way toward the outcome, driven by the prediction error (the gap between what happened "
            "and what was expected)."
        ),
        "read_chart": (
            "The x axis is the trial number and the y axis is associative strength, how strongly "
            "the cue predicts the outcome. The line rises fast at first and slows as it nears the "
            "asymptote, because the prediction error shrinks. Look at how quickly it closes the gap "
            "to the top."
        ),
        "try_this": [
            "With Default (αβ=0.2), strength is about 20 after 1 trial, 67 after 5 and 89 after 10. "
            "Each trial closes 20% of the gap that is left, so gains get smaller over time.",
            "Click Slow learner (αβ=0.05), then Fast learner (αβ=0.6). Slow reaches only about 40 "
            "after 10 trials and 79 after 30; Fast is at 60 after one trial and about 99 after 5.",
            "Click Default (αβ=0.2), then drag Asymptote from 100 to 50. Every point halves and "
            "the line levels off at 50. The asymptote is the most the outcome can support, for "
            "example a weaker reward.",
        ],
        "in_a_study": (
            "You need a conditioning or associative learning task where a cue is paired with an "
            "outcome over many trials. On each trial you record which cues were shown, the outcome "
            "and a response that reflects expectation, such as a rating or anticipatory response. "
            "You fit the learning rate and report it."
        ),
        "common_mistake": (
            "Treating extinction as erasing what was learned. In this model, removing the outcome "
            "simply drives strength back to zero, but real data show the response can return later "
            "on its own or in a new context, so the original learning was not deleted."
        ),
    },
    "ebbinghaus_savings": {
        "what_for": (
            "You use this model to describe how memory fades with time, measured by savings: how "
            "much less effort it takes to relearn something than it took to learn it the first "
            "time. It captures the classic forgetting curve, with fast early loss and slow loss "
            "later."
        ),
        "read_chart": (
            "The x axis is minutes since learning on a log scale, so each grid step is ten times "
            "longer than the one before, from 1 minute to about a month. The y axis is savings in "
            "percent. The line falls steeply in the first hour and then levels off. Read it at one "
            "day and at one week."
        ),
        "try_this": [
            "With Ebbinghaus original, savings is about 57% at 20 minutes, 47% at one hour, 30% at "
            "one day and about 21% at one month. Most of the loss happens in the first hours.",
            "Click Slower decay, then Faster decay. Slower decay keeps about 54% at one day; Faster "
            "decay keeps only about 9%. Both start at 100% at 1 minute.",
            "Click Ebbinghaus original, then drag Exponent from 1.25 to 2. Savings at one day drops "
            "from about 30% to about 16%. Dragging Scale up to 3 instead raises it to about 42%.",
        ],
        "in_a_study": (
            "You need the savings method: a person learns material to a set standard, then "
            "relearns it to the same standard after a delay. You record the trials or time needed "
            "each time and compute savings as the time saved divided by the original time, in "
            "percent. You fit the curve across delays and compare retention between conditions."
        ),
        "common_mistake": (
            "Comparing savings directly with recall percentages. Savings can show memory even when "
            "a person recalls nothing, so the two measures give very different numbers for the "
            "same delay."
        ),
    },
    "practice_power": {
        "what_for": (
            "You use this model to describe how performance speeds up with practice. It says "
            "reaction time drops quickly at first and then more and more slowly toward a floor. "
            "Researchers use it to measure learning rate and the best performance a person can "
            "reach."
        ),
        "read_chart": (
            "The x axis is the number of practice trials and the y axis is response time in "
            "milliseconds. The line starts at the asymptote plus the initial excess on trial 1 and "
            "falls toward the asymptote. Look at how fast the line drops early on and where it "
            "levels off."
        ),
        "try_this": [
            "With Default, response time is 1300 ms on trial 1, about 620 ms by trial 10 and 400 "
            "ms by trial 100. Most of the gain comes in the first ten trials.",
            "Click Novice, then Expert. Novice starts at 1800 ms and is still near 680 ms after 100 "
            "trials; Expert starts at 700 ms and is about 213 ms by trial 100, close to its floor "
            "of 200.",
            "Click Default, then drag Learning rate from 0.5 to 1.0. By trial 10 response time is "
            "already about 400 ms instead of 620, and by trial 100 it is about 310 ms. A higher "
            "rate means faster improvement.",
        ],
        "in_a_study": (
            "You need a task performed many times by the same person, with response time recorded "
            "on every trial, often averaged into blocks. You fit the asymptote, initial excess and "
            "learning rate by nonlinear least squares. The learning rate and the asymptote are the "
            "values usually reported."
        ),
        "common_mistake": (
            "Fitting the curve to data averaged across people and concluding that each person "
            "learns by a power law. Averaging learners with different rates can make a power shape "
            "even when each person's own curve is closer to exponential."
        ),
    },
    "ddm_accuracy": {
        "what_for": (
            "You use this model to explain two-choice decisions as noisy evidence piling up until it "
            "hits one of two bounds. This page shows its prediction for accuracy. Together with "
            "reaction times it lets you separate how good the evidence is from how cautious the "
            "person is."
        ),
        "read_chart": (
            "The x axis is signal strength, such as how coherent a moving dot display is, and the y "
            "axis is the chance of a correct answer. The line starts at 50% when there is no signal "
            "and rises toward 100%. Look at how fast it rises: higher bounds or higher sensitivity "
            "both make it rise faster."
        ),
        "try_this": [
            "With Default, accuracy is about 69% at a signal strength of 0.05, 83% at 0.1 and 96% "
            "at 0.2. Click Cautious (A=1.5): accuracy at 0.05 rises to about 82%, because waiting "
            "for more evidence avoids mistakes.",
            "Click High sensitivity. Accuracy at 0.05 jumps to about 88% and is near 98% at 0.1. "
            "Here the evidence itself is better, not the caution.",
            "Click Default, then drag Bound down to 0.3. The curve rises slowly: about 58% at 0.05 "
            "and still only about 95% at 0.5. A low bound means quick decisions that often go the "
            "wrong way.",
        ],
        "in_a_study": (
            "You need a two-choice task run at several signal strengths. On each trial you record "
            "the signal strength, the choice and the reaction time. You fit the model to accuracy "
            "and reaction times together and report the sensitivity (drift per unit of signal) and "
            "the bound."
        ),
        "common_mistake": (
            "Fitting accuracy alone. In this formula accuracy depends only on bound times "
            "sensitivity, so very different pairs give the same curve; you need reaction times to "
            "tell caution apart from evidence quality."
        ),
    },
    "ddm_rt": {
        "what_for": (
            "You use this model to explain how long two-choice decisions take when noisy evidence "
            "builds up until it hits a bound. This page shows its prediction for mean reaction "
            "time, which splits into decision time plus non-decision time for seeing the stimulus "
            "and making the movement."
        ),
        "read_chart": (
            "The x axis is signal strength and the y axis is mean reaction time in seconds. The "
            "line is highest when there is no signal and falls as the signal gets stronger, toward "
            "the non-decision time, which acts as a floor. Look at the height at zero and how close "
            "the line gets to that floor."
        ),
        "try_this": [
            "With Default, mean reaction time is about 0.99 s with no signal, 0.72 s at 0.2 and "
            "0.51 s at 0.5. Click Cautious (A=1.5): it is about 2.6 s with no signal and 0.65 s at "
            "0.5, because a higher bound needs more evidence.",
            "Click Long non-decision. The whole line moves up by 0.25 s, to about 1.24 s at zero "
            "and 0.76 s at 0.5, without changing shape. Non-decision time adds the same delay to "
            "every trial.",
            "Click Default, then drag Sensitivity from 10 to 25. The time at a signal strength of "
            "0.5 drops from about 0.51 to about 0.41 s, but the time at zero stays at 0.99 s, "
            "because with no signal sensitivity has nothing to act on.",
        ],
        "in_a_study": (
            "You need a two-choice task at several signal strengths, recording the choice and "
            "reaction time on each trial. You fit mean reaction times and accuracy together, "
            "ideally the full reaction time distributions. You report the sensitivity, the bound "
            "and the non-decision time, often comparing the bound between speed and accuracy "
            "instructions."
        ),
        "common_mistake": (
            "Ignoring error reaction times. This simple version predicts that errors and correct "
            "answers take the same time on average, but real errors are often slower or faster, "
            "which needs the extended model with trial-to-trial variability."
        ),
    },
}
