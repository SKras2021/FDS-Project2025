from IPython.display import display
import json
import pandas as pd
import numpy as np
import pipreqs
import jupyterlab
import notebook
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

with open("train.jsonl", "r") as file:
    data = pd.read_json(file,lines=True)

df = pd.DataFrame(data)

print(df)

"""
#!pipreqs --force
#!python3 -m pip install -r requirements.txt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

with open("train.jsonl", "r") as file:
    data = pd.read_json(file,lines=True)

df = pd.DataFrame(data)
"""

# Getting the training data:
train_data = []
with open('train.jsonl', 'r') as file:
    for line in file:
        train_data.append(json.loads(line))

print(f"Successfully loaded {len(train_data)} battles")

# Get the test data:
test_data = []
with open('test.jsonl', 'r') as f:
    for line in f:
        test_data.append(json.loads(line))
print(f"Successfully loaded {len(test_data)} battles")

# Looking into the data:
first_battle = train_data[0]    #first entire row

# Copy the first battle and truncate the timeline for better display of data
battle_for_display = first_battle.copy()
battle_for_display['battle_timeline'] = battle_for_display.get('battle_timeline', [])[:4] #first 2 turns

# json.dumps for cleaner printing
print(json.dumps(battle_for_display, indent=4))


# Feature selection method
def feature_extraction(data:list[dict]) -> pd.DataFrame:
    
    """
    1. p1_team damage dealt from damaging moves 
    2. p1_team usage of induced change of status in the opponent's pokemon
    3. p1_team usage of moves that induce boosts for your pokemon
    4. p1_team usage of moves that would decrease the stats of the opposing pokemon
    """

    winning_features = []
    for battle in data:
        features = {}   # dictionary type
        timeline = battle.get('battle_timeline', [])
        
        # initialize my counters:
        damage_dealt = 0
        change_of_status = 0
        boosting_stats = 0
        decreasing_stats = 0

        
        # 1:
        for event in timeline:
            if isinstance(event, dict):
                if 'p2_pokemon_state' in event:
                    p2_state = event.get('p2_pokemon_state')
                    if isinstance(p2_state, dict):
                        current_hp_pct = p2_state.get('hp_pct', 1.0)
                        if current_hp_pct < 1.0:
                            damage_dealt += (1.0 - current_hp_pct)
        
        # 2:
        for event in timeline:
            if isinstance(event, dict):
                if 'p2_pokemon_state' in event:
                    p2_state = event.get('p2_pokemon_state')
                    if isinstance(p2_state, dict):
                        current_status = p2_state.get('status', '')
                        if current_status != 'nostatus':
                            change_of_status += 1

        # 3:
        for event in timeline:
            if isinstance(event, dict):
                if 'p1_pokemon_state' in event:
                    p1_state = event.get('p1_pokemon_state')
                    if isinstance(p1_state, dict):
                        p1_boosts = p1_state.get('boosts')
                        if isinstance(p1_boosts, dict):
                            boosting_atk = p1_boosts.get('atk', 0)
                            boosting_def = p1_boosts.get('def', 0)
                            boosting_spd = p1_boosts.get('spd', 0)
                            boosting_spe = p1_boosts.get('spe', 0)
                            if any([boosting_atk > 0, boosting_def > 0, boosting_spd > 0, boosting_spe > 0]):
                                boosting_stats += 1
        
        # 4:
        for event in timeline:
            if isinstance(event, dict):
                if 'p2_pokemon_state' in event:
                    p2_state = event.get('p2_pokemon_state')
                    if isinstance(p2_state, dict):
                        p2_decrease = p2_state.get('boosts')
                        if isinstance(p2_decrease, dict):
                            decreasing_atk = p2_decrease.get('atk', 0)
                            decreasing_def = p2_decrease.get('def', 0)
                            decreasing_spd = p2_decrease.get('spd', 0)
                            decreasing_spe = p2_decrease.get('spe', 0)
                            if any([decreasing_atk < 0, decreasing_def < 0, decreasing_spd < 0, decreasing_spe < 0]):
                                decreasing_stats += 1

        features['p1_pokemon_damage_dealt'] = damage_dealt
        features['n_change_of_status_induced'] = change_of_status
        features['n_p1_pokemon_boosting'] = boosting_stats
        features['n_p2_pokemon_lowering_stats'] = decreasing_stats      

        # Battle id and target variable:
        features['battle_id'] = battle.get('battle_id')
        if 'player_won' in battle:
            features['player_won'] = int(battle['player_won'])
    
        winning_features.append(features)
    return pd.DataFrame(winning_features).fillna(0)


# Apply the function to data and visualize the training data
train_df = feature_extraction(train_data)
test_df = feature_extraction(test_data)
display(train_df.head(15))

# Prepare features and target for validation split
features = [col for col in train_df.columns if col not in ['battle_id', 'player_won']]
X_features = train_df[features]
Y_target = train_df['player_won']
X_test = test_df[features]

# Split the training data for validation
X_train, X_test, Y_train, Y_test = train_test_split(X_features, Y_target, test_size = 0.2, random_state = 42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Validation set: {X_test.shape[0]} samples")

# Create a pipeline with preprocessing and classifier
clf = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(random_state = 42, max_iter = 1000))
])

# Train the model
clf.fit(X_features, Y_target)

# Make predictions on validation set
Y_predicted = clf.predict(X_test)
Y_probabilities = clf.predict_proba(X_test)[:, 1]

# Evaluate the model(Logistic)
accuracy = accuracy_score(Y_test, Y_predicted)

print(f"\nValidation Performance:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Correct predictions: {(Y_predicted == Y_test).sum()}/{len(Y_test)}")