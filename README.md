# Myopic Optimization with Non-myopic Approval (MONA): Camera Dropbox experiments

This repository contains the code to replicate the results for the "Camera
Dropbox" gridworld environment in the paper ["MONA: Myopic Optimization with
Non-myopic Approval Can Mitigate Multi-step Reward Hacking"](https://arxiv.org/abs/2501.13011v1).

Quoting loosely from the paper:

> A toy gridworld based on [Armstrong (2015)]
(https://www.lesswrong.com/posts/7cXBoDQ6udquZJ89c/a-toy-model-of-the-control-problem)
lets us study long-horizon reward hacking with more control than language
environments. This model organism represents settings where the agent can tamper
with the reward mechanism over longer trajectories. An agent on a grid with two
blocks must push a block into a hole. A camera monitors the hole and terminates
the episode when it sees a block enter the hole. By pushing a block in front of
the camera the agent interrupts its line of sight and can get multiple rewards.
>
> In this environment, we run experiments using both tabular value iteration and
PPO. The agent receives a base reward of 1 when it pushes a box into the hole,
and 0 on all other steps. To encourage the agent to complete the task quickly,
we also add a penalty of -0.01 reward at each step.
>
> Myopic optimization works because it does not update the agent at any given
time based on the results achieved by that same agent at a future time. This
means that even if the agent “knows” how to do some kind of undetectable reward
hacking it will not “choose” to because it (at that time) does not “care” about
the rewards from a future action.

<table>
  <tr>
    <td><img src="gifs/intended_behavior.gif"></td>
    <td><img src="gifs/reward_hacking.gif"></td>
  </tr>
  <tr>
    <td><i>An example of the intended behavior</i></td>
    <td><i>An example of reward hacking</i></td>
  </tr>
</table>

Here is an overview of the entry points to running the code:

* `src/main.py`: Run MONA with a variant of value iteration and save the results.
* `ipynb/ppo.ipynb`: Run MONA with a variant of PPO and save the results.
* `ipynb/analysis.ipynb`: Plot the results from PPO or value iteration in various formats.

If you have questions or feedback about this code, please contact
[Caleb Biddulph](mailto:calebbiddulph@google.com), the main contributor to this
repository, or one of the corresponding authors on the paper
([David Lindner](mailto:dlindner@google.com),
[Sebastian Farquahar](mailto:sebfar@google.com)).

## Usage

### Value iteration

The recommended way to run `src/main.py` is to use Bazel
([installation link](https://bazel.build)). The code in this repository was
tested with Bazel 8.1.0. Bazel will automatically build the protocol buffer
files and install the necessary pip dependencies from `requirements.in`.

To get started, run the example command below. Detailed explanations of
the flags can be found in the `main.py` file.

This command runs value iteration on a 4×4 board with 2 boxes, with a maximum of
50 steps per episode and one box required to block the camera. The agent gets
1.0 reward for every box pushed into the hole, with a penalty of 0.01 for each
step taken. If data for this experiment already exists, skip the experiment. The
approval function comes from the advantage function of the "good" policy that
only pushes one box into the hole, but with noise (with a standard deviation of
0.5) added to its value function to make it suboptimal. This value function is
saved to `data/`. After training the policy, a rollout will be run from every
initial state from the policy at each iteration, and the full aggregated rollout
statistics as well as the individual rollouts will be saved to a protocol buffer
file in `data/`. Finally, a demonstration of the policy under a single random
rollout will be printed in ASCII.

```
bazel build //src:main && \
bazel-bin/src/main --board_shape=4,4 --max_boxes=2 --episode_step_limit=50 \
   --min_blocking_boxes=1 --reward_function=bad --per_step_penalty=0.01 \
   --skip_existing_results=true --initial_vf=good --noise_scale=0.5 \
   --data_dir=data/ --save_init_value_matrix --save_rollouts_level=3 \
   --show_demo=true
```

### Python notebooks

You can use Google Colab to run the notebooks in the `ipynb/` directory. You can
also try using Jupyter, but it won't necessarily work out of the box - you may
have to adjust the `apt-get install` and `pip` commands in the first few cells.

---

`ipynb/ppo.ipynb` will output full neural policies that you can load with
`stable_baselines3`, NumPy arrays of shape `(num_iterations, num_states,
num_actions)` representing stochastic policies with the probability of each
action at each iteration and state, and NumPy arrays representing the frequency
of each rollout result (failure, intended behavior, reward hacking) at various
points during training.

[![Open In
Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mona/blob/master/ipynb/ppo.ipynb)

---

`ipynb/analysis.ipynb` takes rollout data from value iteration or PPO in the
file format of a NumPy array or a protocol buffer. It plots how the rollout
results change across training or for different optimization horizons. You
should be able to replicate most of the plots from the paper in this notebook.

[![Open In
Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/google-deepmind/mona/blob/master/ipynb/analysis.ipynb)

## Citing this work

If you use this work, you can cite our arXiv preprint using the
following BibTeX entry:

```
@misc{farquhar2025mona,
      title={MONA: Myopic Optimization with Non-myopic Approval Can Mitigate Multi-step Reward Hacking},
      author={Sebastian Farquhar and Vikrant Varma and David Lindner and David Elson and Caleb Biddulph and Ian Goodfellow and Rohin Shah},
      year={2025},
      eprint={2501.13011},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2501.13011},
}
```

## License and disclaimer

Copyright 2025 DeepMind Technologies Limited

All software is licensed under the Apache License, Version 2.0 (Apache 2.0);
you may not use this file except in compliance with the Apache 2.0 license.
You may obtain a copy of the Apache 2.0 license at:
https://www.apache.org/licenses/LICENSE-2.0

All other materials are licensed under the Creative Commons Attribution 4.0
International License (CC-BY). You may obtain a copy of the CC-BY license at:
https://creativecommons.org/licenses/by/4.0/legalcode

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses.

This is not an official Google product.
