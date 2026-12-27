# Exp3: Extensive-Form Game

## Envirments
Leduc Poker is a smaller version of Hold'em that has been designed to preserve the strategic complexity of the original game. In Leduc Poker, the deck features two suits, each containing three cards. The game is played over two rounds: in the first round, each agent receives one private card, and in the second round, a single board card is revealed. Betting is limited to two raises per round, with bet amounts set at 2 in the first round and 4 in the second round.

Kuhn Poker has a deck of three playing cards. The betting starts with the first agent. Each agent can choose to bet or pass. If both agents pass or bet, the cards are revealed, and the agent with the higher card wins the pot. Otherwise, the betting agent wins the pot without revealing the card.


## Installation
```
# Create a python virtual environment with python=3.7.16
conda create -n NFG python=3.7.16
# Activate the environment
conda activate EFG
# Install the requirements
pip install --upgrade pip
pip install -r requirements.txt
```

## Training


```
# Chooose Games: Leduc Poker or Kuhn Poker
python Extensive_Form_Games/main.py --env=leduc_poker --algorithm=uep
python Extensive_Form_Games/main.py --env=kuhn_poker --algorithm=uep
...
```

## Results
The exploitability results will be stored in the corresponding file: /poker_results.