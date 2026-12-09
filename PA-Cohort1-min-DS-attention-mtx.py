import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalMaxPooling1D,
    Input,
    MaxPooling1D,
    TimeDistributed,
    concatenate,
)
from tensorflow.keras.models import Model

# ==============================================================================
# 1. Data Preparation
# ==============================================================================
pa_df = pd.read_csv(
    "~/data/cohort1_DiffWalk_exclude0last_dailyPA.csv"
)
pa_df_cohort4 = pd.read_csv(
    "~/data/cohort1_DiffWalk_exclude0last_otherfeatures.csv"
)
pa_min2_1 = pd.read_pickle(
    "~/data/min_lev_raw.pkl" # Download this from the NHANES website. 
)

pa_min2_std = pa_min2_1.copy()
pa_min2_std["PAXMTSM"] = np.log(pa_min2_std["PAXMTSM"])
pa_min2_std = pa_min2_std.reset_index()

scaler = StandardScaler()
pa_min2_std["PAXMTSM"] = pd.DataFrame(scaler.fit_transform(pa_min2_std[["PAXMTSM"]]))
pa_min2_std = pa_min2_std.drop(columns=["index"])

pa_min3 = pa_min2_std.pivot(
    index=["SEQN", "PAXDAYM"], columns="ID", values="PAXMTSM"
).reset_index()
pa_min3["mask1"] = 1

unobserved_pad = pd.DataFrame(
    [(seqn, day) for seqn in pa_min3["SEQN"].unique() for day in range(2, 9)],
    columns=["SEQN", "PAXDAYM"],
)
unobserved_pad["mask2"] = 1

pa_min4 = pa_min3.merge(unobserved_pad, how="outer")
pa_min4 = pa_min4.sort_values(by=["SEQN", "PAXDAYM"]).reset_index(drop=True)
pa_min4["mask"] = pa_min4[["mask1", "mask2"]].sum(axis=1) - 1
pa_min4 = pa_min4.drop(columns=["mask1", "mask2"]).fillna(0)

# Structure 3D/4D minute-level array: (n_patients, n_days=7, n_minutes=1440, channels=1)
pa_min4_pa = []
for day in range(2, 9):
    tmp = np.array(
        pa_min4[pa_min4["PAXDAYM"] == day].drop(["SEQN", "PAXDAYM", "mask"], axis=1)
    )
    pa_min4_pa.append(np.expand_dims(tmp, axis=2))

pa_min5_pa = np.stack(pa_min4_pa, axis=1)
pa_min5_mask = np.array(pa_min4.pivot(index="SEQN", columns="PAXDAYM", values="mask"))

# ==============================================================================
# 2. Covariates & Target Variable
# ==============================================================================
pa_df_cohort5 = pa_df_cohort4[
    pa_df_cohort4["SEQN"].isin(pa_min4["SEQN"].drop_duplicates())
].reset_index(drop=True)

pa_cols_std = ["PAQ610", "PAQ625", "PAQ640", "PAQ655", "PAQ670"]
scaler1 = StandardScaler()
pa_df_cohort5_std = pd.DataFrame(
    scaler1.fit_transform(pa_df_cohort5[pa_cols_std]),
    columns=pa_cols_std,
)

pa_df_cohort5_gender = pa_df_cohort5["RIAGENDR"] - 1
pa_df_cohort5_dummies = (
    pd.get_dummies(
        pa_df_cohort5[["RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDHHIN2"]].astype(
            "category"
        ),
        drop_first=True,
    )
    * 1
)

pa_df_cleaned_cohort5 = pd.concat(
    [
        pa_df_cohort5[["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"]],
        pa_df_cohort5_std,
        pa_df_cohort5_gender,
        pa_df_cohort5_dummies,
        pa_df_cohort5[["MCQ365A", "MCQ365B", "MCQ370A", "MCQ370B"]],
    ],
    axis=1,
)
pa_df_cleaned_mat_cohort5 = np.array(pa_df_cleaned_cohort5)

y = pa_df_cohort5["DiffWalk"]

# ==============================================================================
# 3. Model Architecture & Callbacks
# ==============================================================================
set_size = pa_min5_pa.shape[1]
channels = 1
input_shape = (set_size, pa_min5_pa.shape[2], channels)

early_stopping = EarlyStopping(
    monitor="val_loss", patience=50, restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=20, min_lr=0.00001
)


def build_feature_extractor():
    model_input = Input(shape=(1440, 1))
    x = Conv1D(32, kernel_size=5, padding="same", activation="relu")(model_input)
    x = MaxPooling1D(pool_size=10)(x)
    x = Dropout(0.10)(x)
    x = Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = GlobalMaxPooling1D()(x)
    x = Dropout(0.10)(x)
    x = Flatten()(x)
    return Model(model_input, x)


class MaskedSelfAttentionPooling(tf.keras.layers.Layer):
    def __init__(self, d_hidden=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_hidden = d_hidden
        self.query_dense = Dense(d_hidden)
        self.key_dense = Dense(d_hidden)
        self.value_dense = Dense(d_hidden)
        self.dropout = Dropout(dropout_rate)

    def call(self, inputs, training=False):
        embeddings, mask = inputs
        mask = tf.cast(mask, tf.float32)
        mask = tf.expand_dims(mask, axis=-1)

        Q = self.query_dense(embeddings)
        K = self.key_dense(embeddings)
        V = self.value_dense(embeddings)

        attn_logits = tf.matmul(Q, K, transpose_b=True) / tf.math.sqrt(
            tf.cast(self.d_hidden, tf.float32)
        )
        attn_logits += (1.0 - tf.transpose(mask, perm=[0, 2, 1])) * -1e9

        attn_weights = tf.nn.softmax(attn_logits, axis=-1)
        attn_weights = self.dropout(attn_weights, training=training)
        attn_weights = attn_weights * tf.transpose(mask, perm=[0, 2, 1])

        attended = tf.matmul(attn_weights, V)
        attended = attended * mask
        attended = self.dropout(attended, training=training)

        sum_attended = tf.reduce_sum(attended, axis=1)
        valid_count = tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
        pooled = sum_attended / valid_count

        return [pooled, attn_weights]


class TimeHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self.epoch_start_time)


# ==============================================================================
# 4. Out-of-Sample K-Fold Training & Attention Extraction
# ==============================================================================
NUM_FOLDS = 5
d_hidden = 2
num_patients = pa_min5_pa.shape[0]
out_of_sample_matrices = np.zeros((num_patients, 7, 7))

kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(kf.split(pa_min5_pa)):
    tf.keras.backend.clear_session()

    train_inputs = {
        "set_input": pa_min5_pa[train_idx],
        "mask_input": pa_min5_mask[train_idx],
        "other_input": pa_df_cleaned_mat_cohort5[train_idx],
    }
    val_inputs = {
        "set_input": pa_min5_pa[val_idx],
        "mask_input": pa_min5_mask[val_idx],
        "other_input": pa_df_cleaned_mat_cohort5[val_idx],
    }
    y_train, y_val = y[train_idx], y[val_idx]

    set_input = Input(shape=input_shape, name="set_input")
    mask_input = Input(shape=(7,), dtype=tf.float32, name="mask_input")
    other_input = Input(shape=(pa_df_cleaned_mat_cohort5.shape[1],), name="other_input")

    feature_nn = build_feature_extractor()
    encoded = TimeDistributed(feature_nn)(set_input)
    pooled, attn_weights = MaskedSelfAttentionPooling(
        d_hidden=d_hidden, name="attention_pooling"
    )([encoded, mask_input])

    x = concatenate([pooled, other_input], axis=1)
    x = Dropout(0.2)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=[set_input, mask_input, other_input], outputs=output)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    model.fit(
        x=train_inputs,
        y=y_train,
        batch_size=64,
        epochs=1000,
        validation_data=(val_inputs, y_val),
        callbacks=[early_stopping, reduce_lr],
        verbose=0,
    )

    extractor_model = Model(inputs=model.inputs, outputs=attn_weights)
    out_of_sample_matrices[val_idx] = extractor_model.predict(val_inputs, verbose=0)

# ==============================================================================
# 5. Group Comparison, FDR Correction & Plotting
# ==============================================================================
consensus_delta = {}
plot_mask = {}

valid_interaction_mask = pa_min5_mask[:, :, None] * pa_min5_mask[:, None, :]

mat_0 = out_of_sample_matrices[y == 0]
m_0 = valid_interaction_mask[y == 0]
mean_0 = np.sum(mat_0 * m_0, axis=0) / (np.sum(m_0, axis=0) + 1e-9)

mat_1 = out_of_sample_matrices[y == 1]
m_1 = valid_interaction_mask[y == 1]
mean_1 = np.sum(mat_1 * m_1, axis=0) / (np.sum(m_1, axis=0) + 1e-9)

consensus_delta[d_hidden] = mean_1 - mean_0

raw_p_values = np.ones((7, 7))
for i in range(7):
    for j in range(7):
        v0 = mat_0[:, i, j][m_0[:, i, j] == 1]
        v1 = mat_1[:, i, j][m_1[:, i, j] == 1]
        if len(v0) > 1 and len(v1) > 1:
            _, p = ttest_ind(v1, v0, equal_var=False)
            raw_p_values[i, j] = p

_, p_adjusted_flat, _, _ = multipletests(
    raw_p_values.flatten(), alpha=0.05, method="fdr_bh"
)
adjusted_p_values = p_adjusted_flat.reshape(7, 7)
plot_mask[d_hidden] = adjusted_p_values > 0.05

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.titlesize": 14,
    }
)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

sns.heatmap(
    mean_0,
    ax=axes[0],
    cmap="Blues",
    annot=True,
    fmt=".3f",
    annot_kws={"size": 12},
    linewidths=0.5,
    linecolor="lightgrey",
    vmin=0,
    vmax=0.35,
    cbar_kws={"label": "Absolute Attention Weight"},
)
axes[0].set_title("Mean Attention Matrix: Group 0")
axes[0].set_xlabel("Key Day (Attended To)")
axes[0].set_ylabel("Query Day (Attending From)")

sns.heatmap(
    mean_1,
    ax=axes[1],
    cmap="Reds",
    annot=True,
    fmt=".3f",
    annot_kws={"size": 12},
    linewidths=0.5,
    linecolor="lightgrey",
    vmin=0,
    vmax=0.35,
    cbar_kws={"label": "Absolute Attention Weight"},
)
axes[1].set_title("Mean Attention Matrix: Group 1")
axes[1].set_xlabel("Key Day (Attended To)")
axes[1].set_ylabel("Query Day (Attending From)")

sns.heatmap(
    consensus_delta[d_hidden],
    ax=axes[2],
    mask=plot_mask[d_hidden],
    cmap="vlag",
    center=0,
    annot=True,
    fmt=".4f",
    linewidths=0.5,
    linecolor="lightgrey",
    cbar_kws={"label": "Out-of-Sample Consensus Delta (Group 1 - Group 0)"},
)
axes[2].set_title("Exploratory Attention Interactions \n(FDR-adjusted p < 0.05)")
axes[2].set_xlabel("Key Day (Attended To)")
axes[2].set_ylabel("Query Day (Attending From)")

output_path = (
    "~/Cohort 1 min two groups.png"
)
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()
