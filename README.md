# Predicting Ranked Rocket League Match Outcomes

ITCS-3156-002 course project
Matthew Raquet

Can machine learning predict who wins a ranked Rocket League match using only pre-match information?

Files
- matches.csv - the dataset - made anonymous incase
- rl_analysis.py - all analysis and models
- collect_ballchasing.py - downloads the data but you need a ballchasing API key in BALLCHASING_TOKEN
- results - output text and tables

Run
- pip install -r requirements.txt
- python rl_analysis.py --data matches.csv --out results