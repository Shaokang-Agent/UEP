# Exp2: Meta-Games

## Envirments
AlphaStar888 and Non-Transitive Mixture Game. 


## Installation
```
# Create a python virtual environment with python=3.8.19
conda create -n NFG python=3.8.19
# Activate the environment
conda activate MG
# Install the requirements
pip install --upgrade pip
pip install -r requirements.txt
```

## Training


```
# Chooose Games: AlphaStar888 or Non-Transitive Mixture Game
# For example: AlphaStar888
python Alphastar888/alphastar_train.py

# For example: Non-Transitive Mixture Game
python Non_Transitive_Mixture_Game/NMM_train.py
...
```

## Results
The exploitability results will be stored in the corresponding file: /result. And python alphastar_plot.py or NMM_plot.py can plot the figure.