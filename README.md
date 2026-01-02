# CLAIM: Curriculum Learning Policy for Influence Maximization in Unknown Social Networks

Official implementation of "CLAIM: Curriculum Learning Policy for Influence Maximization in Unknown Social Networks" (UAI 2021)

**Authors:** Dexun Li, Meghna Lowalekar, Pradeep Varakantham  
**Affiliation:** Singapore Management University  
**Paper:** [UAI 2021 Proceedings](https://ink.library.smu.edu.sg/sis_research/6786)

## Overview

CLAIM addresses the challenge of influence maximization in **unknown real-world social networks** where discovering the network structure is costly. Unlike online social networks where structure is readily available, real-world networks (e.g., homeless youth communities, school networks) require expensive surveys to discover connections.

### Key Innovation

We propose a **sample-efficient reinforcement learning approach** that combines:
- **Goal-directed learning** with novel heuristics for goal generation
- **Curriculum-guided Hindsight Experience Replay (CHER)** for improved sample efficiency
- **Geometric-DQN architecture** for graph-based state representation

This approach learns better network discovery policies with minimal environment interactions - crucial when each interaction involves costly real-world surveys.

## Problem Setting

### Network Discovery
Given:
- Initial set of known nodes S and their neighbors
- Budget of T queries to discover more of the network
- Unknown true network G*

Goal: Select sequence of nodes to query that maximizes influence spread

### Influence Maximization
After discovering subgraph G_T:
- Select k influential nodes ("peer leaders")
- Maximize information diffusion using Independent Cascade Model (ICM)

## Real-World Applications

- **HIV Prevention**: Identifying peer leaders in homeless youth networks
- **Substance Abuse Prevention**: Finding student leaders in school networks  
- **Micro-finance Adoption**: Selecting users to promote financial services
- **Public Health Campaigns**: Optimizing information dissemination

## Key Results

CLAIM achieves **up to 7.51% improvement** over state-of-the-art approaches across multiple real-world datasets:

| Dataset | Network | Improvement |
|---------|---------|-------------|
| Retweet | damascus | 7.51% |
| Retweet | obama | 5.11% |
| Animals | bhp | 5.31% |
| Animals | kcs | 6.20% |
| FSW | zone 2 | 2.12% |

*Even small improvements are significant as they can save lives in HIV prevention scenarios*

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/claim-influence-maximization.git
cd claim-influence-maximization

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Requirements

```
torch>=1.10.0
numpy>=1.20.0
networkx>=2.5
scipy>=1.7.0
matplotlib>=3.3.0
```

## Quick Start

```python
from claim import CLAIMAgent
from environments import NetworkDiscoveryEnv

# Initialize environment with your network
env = NetworkDiscoveryEnv(
    graph=your_graph,
    initial_nodes=5,
    query_budget=5,
    num_seeds=10
)

# Create CLAIM agent
agent = CLAIMAgent(
    hidden_size=64,
    learning_rate=0.001,
    replay_buffer_size=10000
)

# Train the agent
agent.train(
    env=env,
    num_episodes=5000,
    train_graphs=train_graph_list
)

# Use trained policy for network discovery
discovered_subgraph = agent.discover_network(
    initial_state=env.reset()
)

# Run influence maximization on discovered network
influential_nodes = greedy_im(discovered_subgraph, k=10)
```

## Architecture

### CLAIM Framework

```
1. Goal Generation Heuristic
   └─ Computes expected influence based on network estimates
   
2. Network Discovery (Goal-Directed RL)
   ├─ Geometric-DQN with graph convolutions
   ├─ DeepWalk embeddings for node representation
   └─ ε-greedy policy for node selection
   
3. Curriculum-Guided Hindsight Experience Replay
   ├─ Generate pseudo-goals from failed trajectories
   ├─ Balance proximity vs diversity (λ parameter)
   └─ Greedy selection via submodular optimization
   
4. Influence Maximization
   └─ Greedy algorithm on discovered subgraph
```

### Model Components

**Geometric-DQN Network:**
- Graph Convolutional Layers (GCN)
- Differentiable Pooling (DiffPool)
- Fully Connected Layers
- Q-value estimation: Q(state, action, goal)

**State Representation:**
- Current discovered subgraph G_t
- Node features from DeepWalk embeddings
- Adjacency matrix

**Action Space:**
- All unqueried nodes in current subgraph

## Training

### Basic Training

```bash
python train.py \
    --dataset retweet \
    --train_networks copen occupy \
    --test_networks israel damascus \
    --initial_nodes 5 \
    --query_budget 5 \
    --num_seeds 10 \
    --episodes 5000 \
    --batch_size 32
```

### Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset` | Dataset category (retweet/animal/fsw) | retweet |
| `--train_networks` | List of training network names | - |
| `--test_networks` | List of test network names | - |
| `--initial_nodes` | Number of initially known nodes | 5 |
| `--query_budget` | Budget for network queries | 5 |
| `--num_seeds` | Seeds to activate for IM | 10 |
| `--episodes` | Training episodes | 5000 |
| `--learning_rate` | Learning rate | 0.001 |
| `--lambda_init` | Initial λ for proximity-diversity tradeoff | 1.0 |
| `--gamma_lambda` | Decay rate for λ | 0.995 |

### Advanced Training with Custom Networks

```python
from claim import train_claim_agent

# Load your custom networks
train_graphs = load_networks(['network1', 'network2'])
test_graphs = load_networks(['network3'])

# Train with custom configuration
agent = train_claim_agent(
    train_graphs=train_graphs,
    test_graphs=test_graphs,
    config={
        'hidden_size': 64,
        'num_gcn_layers': 2,
        'curriculum_guided': True,
        'hindsight_replay': True
    }
)
```

## Experiments

### Reproduce Paper Results

```bash
# Retweet Networks
python experiments/run_retweet.py

# Animal Contact Networks  
python experiments/run_animal.py

# Female Sex Worker Networks
python experiments/run_fsw.py

# Run all experiments
bash scripts/run_all_experiments.sh
```

### Ablation Studies

```bash
# Without goal-directed learning
python train.py --no_goal_directed

# Without hindsight experience replay
python train.py --no_her

# Without curriculum-guided selection
python train.py --no_curriculum

# Full CLAIM approach
python train.py
```

## Evaluation

### Metrics

- **Influence Score**: Number of nodes influenced in true network G*
- **Improvement**: Percentage gain over baseline approaches
- **Stability**: Mean ± standard deviation across multiple runs
- **Centrality Analysis**: Degree, closeness, and betweenness of discovered nodes

### Comparison with Baselines

- **Random**: Random node selection
- **CHANGE**: Friendship paradox-based approach (Wilder et al. 2018)
- **Geometric-DQN**: Previous state-of-the-art RL approach (Kamarthi et al. 2019)

## Project Structure

```
.
├── claim/
│   ├── agent.py                    # CLAIM agent implementation
│   ├── geometric_dqn.py            # Geometric-DQN architecture
│   ├── goal_generation.py          # Goal generation heuristic
│   ├── cher.py                     # Curriculum-guided HER
│   └── utils.py                    # Utility functions
├── environments/
│   ├── network_discovery_env.py    # RL environment
│   └── influence_spread.py         # ICM simulation
├── datasets/
│   ├── retweet/                    # Twitter retweet networks
│   ├── animal/                     # Animal contact networks
│   └── fsw/                        # FSW networks (confidential)
├── experiments/
│   ├── run_retweet.py
│   ├── run_animal.py
│   └── run_fsw.py
├── baselines/
│   ├── random.py
│   ├── change.py
│   └── geometric_dqn_baseline.py
├── train.py                        # Main training script
├── evaluate.py                     # Evaluation script
└── requirements.txt
```

## Algorithm Details

### Goal Generation Heuristic

The goal value for each initial subgraph is computed using:

1. **Network Structure Assumption**: Uniform degree distribution, tree-like propagation
2. **Diffusion Probability Estimation**: Find p' such that expected influence matches average
3. **Goal Computation**: Calculate expected influence for given initial subgraph

```python
# Simplified pseudocode
def generate_goal(initial_subgraph, network_estimates):
    # Estimate diffusion probability
    p_prime = estimate_diffusion_probability(network_estimates)
    
    # Compute expected layers
    L = compute_tree_depth(initial_subgraph, network_estimates)
    
    # Calculate expected influence (goal)
    goal = compute_expected_influence(initial_subgraph, L, p_prime)
    
    return goal
```

### Curriculum-Guided Experience Selection

Balances two objectives:
- **Proximity**: Select experiences close to desired goals
- **Diversity**: Select diverse states for exploration

```python
# Optimization objective
F(A) = F_prox(A) + λ * F_div(A)

# Proximity: goal similarity
F_prox(A) = Σ (c - |achieved_goal - desired_goal|)

# Diversity: state coverage (facility location)
F_div(A) = Σ max{sim(state_i, state_j)}
```

λ decays over time: initially favor diversity (exploration), later favor proximity (exploitation)

## Citation

```bibtex
@inproceedings{li2021claim,
  title={CLAIM: Curriculum Learning Policy for Influence Maximization in Unknown Social Networks},
  author={Li, Dexun and Lowalekar, Meghna and Varakantham, Pradeep},
  booktitle={Proceedings of the 37th Conference on Uncertainty in Artificial Intelligence (UAI)},
  pages={1455--1465},
  year={2021},
  organization={PMLR}
}
```
