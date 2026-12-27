# Exp1: Norm-Formal Games

## Envirments
Team Rock-Paper-Scissors game (Team RPS). This game extends the classic two-agent zero-sum Rock-Paper-Scissors game to two teams, where each team consists of two independent agents. Each agent can take the action $0$ or $1$. IF both agents in a team choose action $0$, then the team plays Rock; if they both choose $1$, the team plays Scissors; otherwise, the team plays Paper. Although the game has a unique NE where the team plays Rock, Scissors, and Paper with equal probability $1/3$, they cannot achieve the objective when two agents in a team take action independently. Therefore, the actual NE may become that each agent takes the action $0$ or $1$ with $1/2$ probability. 


Seek-attack-defend game (SAD). This game consists of two teams of $N$ agents with the action of {seek_0, seek_1,...,seek_A, attack, defend}. The seeking reward is defined as the reward level of the least seeking behavior if all seeking behaviors differ by at most one. Otherwise, the seeking reward equals zero. Therefore, the maximum seeking reward is achieved when all agents choose the seek_A action. Besides the seeking reward, agents have the attack action and defend actions to plunder and protect rewards against the other team. If at least two agents of the other team play the attack action and all teammates do not play the defend action, the team will lose the seeking reward, and the other team will obtain the rewards. Therefore, each team must properly assign the seek, attack, and defend actions to reach the NE of the game.


## Installation
```
# Create a python virtual environment with python=3.8.19
conda create -n NFG python=3.8.19
# Activate the environment
conda activate NFG
# Install the requirements
pip install --upgrade pip
pip install -r requirements.txt
```

## Training


```
# Chooose Games: Team RPS or SAD
# For example: Team RPS
python Team_RPS/run.py

# For example: SAD
python SAD/run.py
...
```

## Results
The exploitability results will be stored in the corresponding file: /models. And python plot.py can plot the figure.
