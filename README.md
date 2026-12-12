# Flappy Bird DQN (PyTorch)

A simple Deep Q-Network (DQN) project that trains an agent to play **Flappy Bird** using the `flappy-bird-gymnasium` environment.

## Algorithm

- **ML Type:** Deep Reinforcement Learning
- **Method:** Value-based learning
- **Algorithm:** Deep Q-Network (`DQN`)
- **Core Ideas:** Q-learning + neural network function approximation + experience replay + target network

## Definitions

- **Reinforcement Learning (RL):** A learning method where an agent learns by trial and error using rewards.
- **Deep Reinforcement Learning:** RL with deep neural networks to handle complex state spaces.
- **Q-Learning:** Learns the value of taking an action in a state (Q-value).
- **DQN (Deep Q-Network):** A neural-network-based version of Q-learning that predicts Q-values.
- **Experience Replay:** Stores past transitions and trains using random mini-batches for more stable learning.
- **Target Network:** A second network used to compute stable training targets.
- **Epsilon-Greedy Policy:** With probability $\epsilon$, choose a random action (explore); otherwise choose the best known action (exploit).

## Project Structure

- `agent.py` - training and evaluation loop
- `dqn.py` - Q-network model
- `experience_replay.py` - replay memory buffer
- `parameters.yml` - hyperparameters
- `game_flappy_bird.py` - manual keyboard play (spacebar to flap)
- `runs/` - saved models and logs

## Requirements

- Python 3.10+ (works in your Conda base too)
- PyTorch
- Gymnasium
- flappy-bird-gymnasium
- PyYAML
- pygame

Install dependencies from [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install torch gymnasium flappy-bird-gymnasium pyyaml pygame
```

## Train the Agent

```bash
python agent.py flappybirdv0 --train
```

This will:
- train continuously (until you stop it)
- save the best model to `runs/flappybirdv0.pt`
- write best-reward logs to `runs/flappybirdv0.log`

## Run the Trained Agent (Render)

```bash
python agent.py flappybirdv0
```

## Play Manually

```bash
python game_flappy_bird.py
```

Use **Space** to flap.

## Hyperparameters

Edit `parameters.yml`:

- `epsilon_init`, `epsilon_min`, `epsilon_decay`
- `alpha` (learning rate)
- `gamma` (discount factor)
- `replay_memory_size`
- `mini_batch_size`
- `network_sync_rate`
- `reward_threshold`

## Notes

- Device is selected automatically in this order: `mps` -> `cuda` -> `cpu`.
- Gymnasium may print observation-space warnings for this environment; training can still proceed.
- If `python` is not found in your shell, run with your full interpreter path (for example from Conda).
