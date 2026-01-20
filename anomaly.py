import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("charts", exist_ok=True)

# -------------------------------------------------
# Helper function
# -------------------------------------------------
def load_multiple_files(file_paths, usecols):
    dfs = []
    for path in file_paths:
        dfs.append(pd.read_csv(path, usecols=usecols))
    return pd.concat(dfs, ignore_index=True)

# -------------------------------------------------
# FILE PATHS
# -------------------------------------------------
enrol_files = [
    r"E:\aadhardata\data\enrolment\1.csv",
    r"E:\aadhardata\data\enrolment\2.csv",
    r"E:\aadhardata\data\enrolment\3.csv"
]

bio_files = [
    r"E:\aadhardata\data\BIOMETRIC\1.csv",
    r"E:\aadhardata\data\BIOMETRIC\2.csv",
    r"E:\aadhardata\data\BIOMETRIC\3.csv",
    r"E:\aadhardata\data\BIOMETRIC\4.csv"
]

demo_files = [
    r"E:\aadhardata\data\DEMOGRAPHIC\1.csv",
    r"E:\aadhardata\data\DEMOGRAPHIC\2.csv",
    r"E:\aadhardata\data\DEMOGRAPHIC\3.csv",
    r"E:\aadhardata\data\DEMOGRAPHIC\4.csv",
    r"E:\aadhardata\data\DEMOGRAPHIC\5.csv"
]

# -------------------------------------------------
# LOAD + AGGREGATE ENROLMENT
# -------------------------------------------------
df_enrol = load_multiple_files(
    enrol_files,
    ['state', 'age_0_5', 'age_5_17', 'age_18_greater']
)

enrol_state = df_enrol.groupby('state', as_index=False).sum()
enrol_state['total_enrolment'] = (
    enrol_state['age_0_5'] +
    enrol_state['age_5_17'] +
    enrol_state['age_18_greater']
)

# -------------------------------------------------
# LOAD + AGGREGATE BIOMETRIC
# -------------------------------------------------
df_bio = load_multiple_files(
    bio_files,
    ['state', 'bio_age_5_17', 'bio_age_17_']
)

bio_state = df_bio.groupby('state', as_index=False).sum()
bio_state['total_bio_updates'] = (
    bio_state['bio_age_5_17'] +
    bio_state['bio_age_17_']
)

# -------------------------------------------------
# LOAD + AGGREGATE DEMOGRAPHIC
# -------------------------------------------------
df_demo = load_multiple_files(
    demo_files,
    ['state', 'demo_age_5_17', 'demo_age_17_']
)

demo_state = df_demo.groupby('state', as_index=False).sum()
demo_state['total_demo_updates'] = (
    demo_state['demo_age_5_17'] +
    demo_state['demo_age_17_']
)

# -------------------------------------------------
# COMBINE ALL → STATE SCORECARD
# -------------------------------------------------
scorecard = (
    enrol_state[['state', 'total_enrolment']]
    .merge(bio_state[['state', 'total_bio_updates']], on='state')
    .merge(demo_state[['state', 'total_demo_updates']], on='state')
)

scorecard['bio_update_rate'] = (
    scorecard['total_bio_updates'] / scorecard['total_enrolment']
)

scorecard['demo_update_rate'] = (
    scorecard['total_demo_updates'] / scorecard['total_enrolment']
)

scorecard['child_enrolment_share'] = (
    (enrol_state['age_0_5'] + enrol_state['age_5_17']) /
    enrol_state['total_enrolment']
)

# -------------------------------------------------
# ANOMALY DETECTION (BIO UPDATE DEFICIT)
# -------------------------------------------------
mean_bio = scorecard['bio_update_rate'].mean()
std_bio = scorecard['bio_update_rate'].std()

scorecard['bio_anomaly'] = (
    (scorecard['bio_update_rate'] < mean_bio - std_bio) &
    (scorecard['total_enrolment'] > scorecard['total_enrolment'].median())
)

# -------------------------------------------------
# 📊 VISUAL 1: ENROLMENT
# -------------------------------------------------
plt.figure(figsize=(12,6))
plt.bar(scorecard['state'], scorecard['total_enrolment'], color='skyblue')
plt.xticks(rotation=90)
plt.ylabel("Total Enrolment")
plt.title("State-wise Aadhaar Enrolment")
plt.tight_layout()
plt.savefig("charts/state_wise_enrolment.png", dpi=300)

plt.show()

# -------------------------------------------------
# 📊 VISUAL 2: BIOMETRIC UPDATE RATE (WITH ANOMALIES)
# -------------------------------------------------
plt.figure(figsize=(12,6))
plt.bar(scorecard['state'], scorecard['bio_update_rate'], color='lightgray')
plt.axhline(mean_bio, color='blue', linestyle='--', label='National Avg')

plt.scatter(
    scorecard[scorecard['bio_anomaly']]['state'],
    scorecard[scorecard['bio_anomaly']]['bio_update_rate'],
    color='red',
    label='Anomalous States',
    zorder=3
)

plt.xticks(rotation=90)
plt.ylabel("Biometric Update Rate")
plt.title("Biometric Update Rates with Anomalies")
plt.legend()
plt.tight_layout()
plt.savefig("charts/biometric_update_rate_anomalies.png", dpi=300)

plt.show()

# -------------------------------------------------
# 📊 VISUAL 3: DEMOGRAPHIC UPDATE RATE
# -------------------------------------------------
plt.figure(figsize=(12,6))
plt.bar(scorecard['state'], scorecard['demo_update_rate'], color='lightgreen')
plt.axhline(
    scorecard['demo_update_rate'].mean(),
    color='blue',
    linestyle='--',
    label='National Avg'
)
plt.xticks(rotation=90)
plt.ylabel("Demographic Update Rate")
plt.title("State-wise Demographic Update Rates")
plt.legend()
plt.tight_layout()
plt.savefig("charts/demographic_update_rate.png", dpi=300)

plt.show()

# -------------------------------------------------
# SAVE SCORECARD
# -------------------------------------------------
scorecard.sort_values(
    by='bio_update_rate',
    ascending=False
).to_csv("state_scorecard.csv", index=False)

print("\nState Scorecard saved as state_scorecard.csv")
print(scorecard.head())
