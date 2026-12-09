import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Flatten,
    Input,
    TimeDistributed,
    concatenate,
)
from tensorflow.keras.models import Model

# ==============================================================================
# 1. Data Preparation
# ==============================================================================
pa_df = pd.read_csv("~/data/cohort1_DiffWalk_exclude0last_dailyPA.csv")
pa_df = pa_df.sort_values("SEQN").reset_index(drop=True)
pa_df_cohort4 = pd.read_csv(
    "~/data/cohort1_LowFunction_exclude0last_otherfeatures.csv"
)

pa_day_id = (
    pa_df.groupby("SEQN")["SEQN"]
    .apply(lambda x: list(range(len(x))))
    .explode()
    .rename("ID")
    .reset_index()
)
pa_day2_std = pd.concat(
    [pa_day_id, pa_df.drop(columns="SEQN")], axis=1
)
pa_day2_std["mask1"] = 1

unobserved_pad = pd.DataFrame(
    [(seqn, day_id) for seqn in pa_day2_std["SEQN"].unique() for day_id in range(1, 8)],
    columns=["SEQN", "ID"],
)
unobserved_pad["mask2"] = 1

pa_day3_std = pa_day2_std.merge(unobserved_pad, how="outer")
pa_day3_std["mask"] = pa_day3_std[["mask1", "mask2"]].sum(axis=1) - 1
pa_day4_std = pa_day3_std.drop(columns=["mask1", "mask2"]).fillna(0)

# Structure 3D daily array: (n_patients, n_days=7, n_daily_features)
pa_day4_pa = [
    np.array(
        pa_day4_std[pa_day4_std["ID"] == day_id].drop(
            ["SEQN", "ID", "mask"], axis=1
        )
    )
    for day_id in range(1, 8)
]
pa_day5_pa = np.stack(pa_day4_pa, axis=1)
pa_day5_mask = np.array(
    pa_day4_std.pivot(index="SEQN", columns="ID", values="mask")
)

# ==============================================================================
# 2. Covariates & Target Variable
# ==============================================================================
pa_df_cohort5 = pa_df_cohort4[
    pa_df_cohort4["SEQN"].isin(pa_day4_std["SEQN"].drop_duplicates())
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
        pa_df_cohort5[
            ["RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDHHIN2"]
        ].astype("category"),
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
# 3. Model Layers, Callbacks & Evaluation Helpers
# ==============================================================================
set_size = pa_day5_pa.shape[1]
input_shape = (set_size, pa_day5_pa.shape[2])
other_dim = pa_df_cleaned_mat_cohort5.shape[1]


def build_feature_extractor():
    model_input = Input(shape=(pa_day5_pa.shape[2], 1))
    x = Flatten()(model_input)
    return Model(model_input, x)


class MaskedAverage(tf.keras.layers.Layer):
    def call(self, inputs):
        embeddings, mask = inputs
        mask = tf.cast(mask, tf.float32)
        mask = tf.expand_dims(mask, axis=-1)
        masked = embeddings * mask
        summed = tf.reduce_sum(masked, axis=1)
        counts = tf.reduce_sum(mask, axis=1) + 1e-8
        return summed / counts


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
        attended = self.dropout(attended, training=training)
        return tf.reduce_mean(attended, axis=1)


class TimeHistory(Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self.epoch_start_time)


def evaluate_predictions(y_true, y_pred, mask, opt_thres):
    small_idx = mask.sum(axis=1) < 6
    large_idx = mask.sum(axis=1) >= 6

    if np.sum(small_idx * y_true) == 0 or len(np.unique(y_true[small_idx])) < 2:
        auc_small = np.nan
    else:
        auc_small = roc_auc_score(y_true[small_idx], y_pred[small_idx])

    auc_large = (
        roc_auc_score(y_true[large_idx], y_pred[large_idx])
        if len(np.unique(y_true[large_idx])) > 1
        else np.nan
    )

    pred_class = (y_pred.reshape(-1) > opt_thres).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_pred),
        "accuracy": np.mean(y_true == pred_class),
        "f1": f1_score(y_true, pred_class, zero_division=0),
        "precision": precision_score(y_true, pred_class, zero_division=0),
        "recall": recall_score(y_true, pred_class, zero_division=0),
        "small_n": int(np.sum(small_idx)),
        "auc_small": auc_small,
        "auc_large": auc_large,
    }


def build_deepset_model(pooling_type="attention", d_hidden=4, dropout_rate=0.2):
    set_input = Input(shape=input_shape, name="set_input")
    mask_input = Input(shape=(set_size,), dtype=tf.float32, name="mask_input")
    other_input = Input(shape=(other_dim,), name="other_input")

    feature_nn = build_feature_extractor()
    encoded = TimeDistributed(feature_nn)(set_input)

    if pooling_type == "attention":
        pooled = MaskedSelfAttentionPooling(
            d_hidden=d_hidden, dropout_rate=dropout_rate
        )([encoded, mask_input])
    else:
        pooled = MaskedAverage()([encoded, mask_input])

    x = concatenate([pooled, other_input], axis=1)
    x = Dense(4, activation="relu")(x)
    x = Dropout(dropout_rate)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=[set_input, mask_input, other_input], outputs=output)
    model.compile(
        optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
    )
    return model


def run_repeated_splits(
    pooling_type="attention",
    n_seeds=100,
    epochs=500,
    stratify_by_mask=True,
):
    train_records = []
    test_records = []

    strat_target = (
        pd.concat([pd.Series((pa_day5_mask.sum(axis=1) < 6).astype(int)), y], axis=1)
        if stratify_by_mask
        else y
    )

    for seed in range(n_seeds):
        day_train, day_test, mask_train, mask_test, other_train, other_test, y_train, y_test = (
            train_test_split(
                pa_day5_pa,
                pa_day5_mask,
                pa_df_cleaned_mat_cohort5,
                y,
                test_size=0.2,
                random_state=seed,
                stratify=strat_target,
            )
        )

        early_stopping = EarlyStopping(
            monitor="val_loss", patience=50, restore_best_weights=True
        )
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6
        )

        model = build_deepset_model(pooling_type=pooling_type)
        model.fit(
            x={
                "set_input": day_train,
                "mask_input": mask_train,
                "other_input": other_train,
            },
            y=y_train,
            batch_size=64,
            epochs=epochs,
            validation_split=0.2,
            callbacks=[early_stopping, reduce_lr, TimeHistory()],
            verbose=0,
        )

        pred_train = model.predict(
            x={
                "set_input": day_train,
                "mask_input": mask_train,
                "other_input": other_train,
            },
            verbose=0,
        ).reshape(-1)
        pred_test = model.predict(
            x={
                "set_input": day_test,
                "mask_input": mask_test,
                "other_input": other_test,
            },
            verbose=0,
        ).reshape(-1)

        thresholds = np.arange(1000) / 1000.0
        f1_scores = [
            f1_score(y_train, (pred_train > thres).astype(int), zero_division=0)
            for thres in thresholds
        ]
        opt_thres = thresholds[int(np.argmax(f1_scores))]

        train_records.append(
            evaluate_predictions(y_train, pred_train, mask_train, opt_thres)
        )
        test_records.append(
            evaluate_predictions(y_test, pred_test, mask_test, opt_thres)
        )

        del model
        K.clear_session()

    return pd.DataFrame(train_records), pd.DataFrame(test_records)


# ==============================================================================
# 4. Experiments & Saving Results
# ==============================================================================
train_res, test_res = run_repeated_splits(
    pooling_type="attention",
    n_seeds=100,
    epochs=1000,
    stratify_by_mask=True,
)
train_res.to_csv(os.path.expanduser("~/Deepset_cohort1_DiffWalk_daily_train.csv"), index=False)
test_res.to_csv(os.path.expanduser("~/Deepset_cohort1_DiffWalk_daily_test.csv"), index=False)

train_res3, test_res3 = run_repeated_splits(
    pooling_type="average",
    n_seeds=100,
    epochs=500,
    stratify_by_mask=False,
)
train_res3.to_csv(os.path.expanduser("~/Deepset_cohort2_LowFunc_daily_train.csv"), index=False)
test_res3.to_csv(os.path.expanduser("~/Deepset_cohort2_LowFunc_daily_test.csv"), index=False)
