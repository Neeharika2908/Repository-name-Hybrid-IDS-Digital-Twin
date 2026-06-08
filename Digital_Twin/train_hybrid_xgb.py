import pandas as pd
import numpy as np
import joblib
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# LOAD MODELS
# =====================================================

# -------------------------
# UNSW
# -------------------------

unsw_model = joblib.load(
    "unsw_model_hybrid.pkl"
)

unsw_scaler = joblib.load(
    "unsw_scaler_hybrid.pkl"
)

unsw_iforest = joblib.load(
    "isolation_forest.pkl"
)

# -------------------------
# CICIDS
# -------------------------

cicids_model = joblib.load(
    "cicids_model.pkl"
)

cicids_scaler = joblib.load(
    "cicids_scaler.pkl"
)

cicids_iforest = joblib.load(
    "cicids_iforest.pkl"
)

# -------------------------
# NSL-KDD
# -------------------------

nsl_model = joblib.load(
    "nslkdd_model.pkl"
)

nsl_scaler = joblib.load(
    "nslkdd_scaler.pkl"
)

nsl_iforest = joblib.load(
    "nslkdd_iforest.pkl"
)

print("\nAll Models Loaded Successfully")

# =====================================================
# DIGITAL TWIN GRAPH
# =====================================================

def draw_digital_twin(attacked_nodes):

    G = nx.Graph()

    nodes = [
        "IoT_1",
        "IoT_2",
        "Router",
        "Firewall",
        "Server",
        "Database",
        "Client"
    ]

    G.add_nodes_from(nodes)

    edges = [
        ("IoT_1","Router"),
        ("IoT_2","Router"),
        ("Router","Firewall"),
        ("Firewall","Server"),
        ("Server","Database"),
        ("Client","Firewall")
    ]

    G.add_edges_from(edges)

    colors = []

    for node in G.nodes():

        if node in attacked_nodes:
            colors.append("red")

        else:
            colors.append("green")

    plt.figure(figsize=(10,7))

    pos = nx.spring_layout(
        G,
        seed=42
    )

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color=colors,
        node_size=3000,
        font_weight="bold"
    )

    plt.title(
        "Integrated Hybrid IDS Digital Twin"
    )

    plt.savefig(
        "integrated_digital_twin.png"
    )

    plt.show()

# =====================================================
# UNSW TESTING
# =====================================================

print("\n==============================")
print("UNSW TESTING")
print("==============================")

unsw_df = pd.read_parquet(
    "Digital_Twin/dataset/UNSW_NB15_testing-set.parquet"
)

X_unsw = unsw_df.drop(
    columns=["label", "attack_cat"]
)

y_unsw = unsw_df["label"]

# Encode categorical columns
for col in ["proto", "service", "state"]:

    le = LabelEncoder()

    X_unsw[col] = le.fit_transform(
        X_unsw[col].astype(str)
    )

# SAME TRAIN TEST SPLIT
X_train_unsw, X_test_unsw, y_train_unsw, y_test_unsw = train_test_split(
    X_unsw,
    y_unsw,
    test_size=0.2,
    random_state=42,
    stratify=y_unsw
)

# SAME SCALING
X_test_unsw_scaled = unsw_scaler.transform(
    X_test_unsw
)

# SAME ISOLATION FOREST SCORE
unsw_test_score = unsw_iforest.decision_function(
    X_test_unsw_scaled
)

unsw_test_flag = (
    unsw_test_score < 0
).astype(int)

# SAME HYBRID FEATURES
X_test_unsw_hybrid = np.column_stack(
    (
        X_test_unsw_scaled,
        unsw_test_score,
        unsw_test_flag
    )
)

# SAME PREDICTION
unsw_pred = unsw_model.predict(
    X_test_unsw_hybrid
)

# SAME TESTING ACCURACY
unsw_acc = accuracy_score(
    y_test_unsw,
    unsw_pred
)

print(
    "\nUNSW Testing Accuracy:",
    round(unsw_acc * 100, 2),
    "%"
)
# =====================================================
# CICIDS TESTING
# =====================================================

print("\n==============================")
print("CICIDS TESTING")
print("==============================")

cicids_df = pd.read_csv(
    "Digital_Twin/dataset/CICIDS.csv"
)

cicids_df.columns = (
    cicids_df.columns.str.strip()
)

label_encoder = LabelEncoder()

cicids_df["Label"] = label_encoder.fit_transform(
    cicids_df["Label"]
)

X_cicids = cicids_df.drop(
    "Label",
    axis=1
)

y_cicids = cicids_df["Label"]

X_cicids.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

X_cicids.fillna(
    0,
    inplace=True
)

# SAME SPLIT AS TRAIN FILE

X_train_cicids, X_test_cicids, y_train_cicids, y_test_cicids = train_test_split(
    X_cicids,
    y_cicids,
    test_size=0.2,
    random_state=42
)

# Scaling

X_test_cicids_scaled = cicids_scaler.transform(
    X_test_cicids
)

# Isolation Forest Scores

test_score_cicids = cicids_iforest.decision_function(
    X_test_cicids_scaled
)

# Hybrid Features

X_test_cicids_hybrid = np.column_stack(
    (
        X_test_cicids_scaled,
        test_score_cicids
    )
)

# Prediction

cicids_pred = cicids_model.predict(
    X_test_cicids_hybrid
)

# Accuracy

cicids_acc = accuracy_score(
    y_test_cicids,
    cicids_pred
)

print(
    "\nCICIDS Testing Accuracy:",
    round(cicids_acc * 100, 2),
    "%"
)

# =====================================================
# NSL-KDD TESTING
# =====================================================

print("\n==============================")
print("NSL-KDD TESTING")
print("==============================")

column_names = [
'duration','protocol_type','service','flag',
'src_bytes','dst_bytes','land',
'wrong_fragment','urgent','hot',
'num_failed_logins','logged_in',
'num_compromised','root_shell',
'su_attempted','num_root',
'num_file_creations','num_shells',
'num_access_files','num_outbound_cmds',
'is_host_login','is_guest_login',
'count','srv_count','serror_rate',
'srv_serror_rate','rerror_rate',
'srv_rerror_rate','same_srv_rate',
'diff_srv_rate','srv_diff_host_rate',
'dst_host_count','dst_host_srv_count',
'dst_host_same_srv_rate',
'dst_host_diff_srv_rate',
'dst_host_same_src_port_rate',
'dst_host_srv_diff_host_rate',
'dst_host_serror_rate',
'dst_host_srv_serror_rate',
'dst_host_rerror_rate',
'dst_host_srv_rerror_rate',
'label','difficulty'
]

train_df = pd.read_csv(
    "Digital_Twin/dataset/KDDTrain+.txt",
    names=column_names
)

test_df = pd.read_csv(
    "Digital_Twin/dataset/KDDTest+.txt",
    names=column_names
)

nsl_df = pd.concat(
    [train_df, test_df],
    ignore_index=True
)

# Binary Labels

nsl_df["label"] = nsl_df["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

# Encode categorical columns

for col in [
    "protocol_type",
    "service",
    "flag"
]:

    le = LabelEncoder()

    nsl_df[col] = le.fit_transform(
        nsl_df[col].astype(str)
    )

X_nsl = nsl_df.drop(
    columns=["label", "difficulty"]
)

y_nsl = nsl_df["label"]

# SAME SPLIT AS TRAIN FILE

X_train_nsl, X_test_nsl, y_train_nsl, y_test_nsl = train_test_split(
    X_nsl,
    y_nsl,
    test_size=0.2,
    random_state=42,
    stratify=y_nsl
)

# Scaling

X_test_nsl_scaled = nsl_scaler.transform(
    X_test_nsl
)

# Isolation Forest Scores

test_score_nsl = nsl_iforest.decision_function(
    X_test_nsl_scaled
)

# Hybrid Features

X_test_nsl_hybrid = np.column_stack(
    (
        X_test_nsl_scaled,
        test_score_nsl
    )
)

# Prediction

nsl_pred = nsl_model.predict(
    X_test_nsl_hybrid
)

# Accuracy

nsl_acc = accuracy_score(
    y_test_nsl,
    nsl_pred
)

print(
    "\nNSL-KDD Testing Accuracy:",
    round(nsl_acc * 100, 2),
    "%"
)

# =====================================================
# INTEGRATED HYBRID IDS
# =====================================================

print("\n==============================")
print("INTEGRATED HYBRID IDS")
print("==============================")

# Combine ALL testing labels

y_true = np.concatenate([
    y_test_unsw.values,
    y_test_cicids.values,
    y_test_nsl.values
])

# Combine ALL predictions

y_pred = np.concatenate([
    unsw_pred,
    cicids_pred,
    nsl_pred
])

# =====================================================
# METRICS
# =====================================================

integrated_acc = accuracy_score(
    y_true,
    y_pred
)

integrated_precision = precision_score(
    y_true,
    y_pred,
    average='weighted'
)

integrated_recall = recall_score(
    y_true,
    y_pred,
    average='weighted'
)

integrated_f1 = f1_score(
    y_true,
    y_pred,
    average='weighted'
)

print(
    "\nIntegrated Accuracy:",
    round(integrated_acc * 100, 2),
    "%"
)

print(
    "\nIntegrated Precision:",
    round(integrated_precision * 100, 2),
    "%"
)

print(
    "Integrated Recall:",
    round(integrated_recall * 100, 2),
    "%"
)

print(
    "Integrated F1-Score:",
    round(integrated_f1 * 100, 2),
    "%"
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\n==============================")
print("INTEGRATED CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Attack"]
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
)

disp.plot()

plt.title(
    "Integrated Hybrid IDS Confusion Matrix"
)

plt.savefig(
    "integrated_confusion_matrix.png"
)

plt.show()

# =====================================================
# DIGITAL TWIN GRAPH
# =====================================================

draw_digital_twin(
    ["IoT_2", "Server"]
)

print(
    "\nIntegrated Hybrid IDS Execution Completed"
)