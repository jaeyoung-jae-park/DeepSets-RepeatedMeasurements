import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

current_path = os.getcwd()

pa_df = pd.read_csv(current_path + '~/data/cohort2_LowFunction_exclude0last_dailyPA.csv')
pa_df_cohort4 = pd.read_csv(current_path + '~/data/cohort2_LowFunction_exclude0last_otherfeatures.csv')
pa_min2_1 = pd.read_pickle(current_path + '~/data/min_lev_raw.pkl') # This should be downloaded from the NHANES website due to its file size. 
pa_min2_2 = pa_min2_1[pa_min2_1.SEQN.isin(pa_df.SEQN)]


pa_min2_std = pa_min2_2.copy()
pa_min2_std.PAXMTSM = np.log(pa_min2_std.PAXMTSM)
pa_min2_std.reset_index(inplace=True)

scaler = StandardScaler()
pa_min2_std['PAXMTSM'] = pd.DataFrame(scaler.fit_transform(pa_min2_std[['PAXMTSM']]))
pa_min2_std = pa_min2_std.drop(columns = ['index'])
pa_min2_std['PAXPREDM'].value_counts()
pa_min3 = pa_min2_std.pivot(index = ["SEQN","PAXDAYM"], columns = 'ID', values = 'PAXMTSM').reset_index()
pa_min3['mask1'] = 1

unobserved_pad = pd.DataFrame(np.array([(SEQN, ID) for SEQN in pa_min3['SEQN'].unique() for ID in range(2,9)]))
unobserved_pad = unobserved_pad.rename({0: "SEQN", 1: "PAXDAYM"}, axis = 1)
unobserved_pad['mask2'] = 1

pa_min4 = pa_min3.merge(unobserved_pad, how = 'outer')
pa_min4 = pa_min4.sort_values(by=['SEQN', 'PAXDAYM']).reset_index(drop=True)


pa_min4['mask'] = pa_min4[['mask1', 'mask2']].sum(axis = 1) -1
pa_min4 = pa_min4.drop(columns = ['mask1', 'mask2'])
pa_min4 = pa_min4.fillna(0)

pa_min4['mask'].value_counts()
## Structure data
pa_min4_pa = []

for i in range(2,9):
    tmp = np.array(pa_min4[pa_min4['PAXDAYM'] == i].drop(['SEQN','PAXDAYM','mask'], axis = 1))
    # MUST expand on axis=2 to create the (1440, 1) shape expected by Conv1D
    pa_min4_pa.append(np.expand_dims(tmp, axis=2))  

pa_min5_pa = np.stack([pa_min4_pa[0], pa_min4_pa[1], pa_min4_pa[2], pa_min4_pa[3], 
                       pa_min4_pa[4], pa_min4_pa[5],pa_min4_pa[6]], axis = 1)
pa_min5_mask = np.array(pa_min4.pivot(index = "SEQN",columns = 'PAXDAYM',values = "mask"))
pa_df_cohort5 = pa_df_cohort4[pa_df_cohort4['SEQN'].isin(pa_min4['SEQN'].drop_duplicates())]
pa_df_cohort5 = pa_df_cohort5.reset_index().drop(columns = 'index')

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

scaler1 = StandardScaler()
scaler1.fit(pa_df_cohort5[['PAQ610', 'PAQ625', 'PAQ640', 'PAQ655','PAQ670']])
pa_df_cohort5_std = pd.DataFrame(scaler1.transform(pa_df_cohort5[['PAQ610', 'PAQ625', 'PAQ640', 'PAQ655','PAQ670']]),
                          columns = ['PAQ610', 'PAQ625', 'PAQ640', 'PAQ655','PAQ670'])
pa_df_cohort5_gender = pa_df_cohort5['RIAGENDR']-1
pa_df_cohort5_dummies = pd.get_dummies(pa_df_cohort5[['RIDAGEYR', 'RIDRETH1', 'DMDEDUC2', 'DMDMARTL','INDHHIN2']].astype('category'), drop_first=True)*1
pa_df_cohort5_dummies
pa_df_cleaned_cohort5 = pd.concat([pa_df_cohort5[['PAQ605','PAQ620','PAQ635','PAQ650','PAQ665']], pa_df_cohort5_std,
                                   pa_df_cohort5_gender, pa_df_cohort5_dummies, pa_df_cohort5[[ 'MCQ365A', 'MCQ365B', 'MCQ370A', 'MCQ370B']]], axis = 1)
pa_df_cleaned_mat_cohort5 = np.array(pa_df_cleaned_cohort5)
### Create a vector for y
y = pa_df_cohort5['LowPhysFunc']
y.value_counts()


from tensorflow.keras.layers import Input,  Flatten, Dense, Dropout, GRU, Conv1D, MaxPooling1D, GlobalMaxPooling1D, Reshape, Layer #, Conv2D, MaxPooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow import keras
import tensorflow as tf

set_size = pa_min5_pa.shape[1]
channels = 1 # pa_min5_pa.shape[-1]
input_shape = (set_size, pa_min5_pa.shape[2], channels) # 1440 #, channels

d_hidden = 2

def build_feature_extractor():
    model_input = Input(shape=(1440,1))
    x = Conv1D(32, kernel_size = 5, padding="same", activation="relu")(model_input)
    x = MaxPooling1D(pool_size = 10)(x)
    x = Dropout(0.10)(x)
    x = Conv1D(64, kernel_size = 3, padding="same", activation="relu")(x)
    x = GlobalMaxPooling1D()(x)
    x = Dropout(0.10)(x)
    x = Flatten()(x)
    return Model(model_input, x)

from tensorflow.keras.layers import TimeDistributed, concatenate

# --- NEW: Masked Gated Attention MIL Pooling Layer ---
class MaskedGatedAttentionMILPooling(tf.keras.layers.Layer):
    def __init__(self, d_hidden=64, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_hidden = d_hidden
        # Gated attention components (Ilse et al. 2018)
        self.v_dense = Dense(d_hidden, activation='tanh', use_bias=False)
        self.u_dense = Dense(d_hidden, activation='sigmoid', use_bias=False)
        self.w_dense = Dense(1, use_bias=False)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)

    def call(self, inputs, training=False):
        embeddings, mask = inputs # embeddings: (batch, set_size, d_model)
        
        # Format mask to match instance dimensions -> (batch, set_size, 1)
        mask = tf.expand_dims(tf.cast(mask, tf.float32), axis=-1) 
        
        # 1. Gated Attention mechanism to score instances independently
        gated_v = self.v_dense(embeddings)    # tanh(V * x_m)
        gated_u = self.u_dense(embeddings)    # sigm(U * x_m)
        attn_logits = self.w_dense(gated_v * gated_u) # Shape: (batch, set_size, 1)
        
        # 2. Apply padding mask directly to the linear scores before softmax
        # Padded elements receive a massive negative value so their softmax weight drops to 0
        attn_logits += (1.0 - mask) * -1e9 
        
        # 3. Softmax across the set_size dimension (axis=1)
        attn_weights = tf.nn.softmax(attn_logits, axis=1) 
        attn_weights = self.dropout(attn_weights, training=training)
        
        # Force exact zero weight for masked slots to prevent numerical leakage
        attn_weights = attn_weights * mask 
        
        # 4. Weighted sum to compress instances into a single fixed bag embedding
        # (batch, set_size, 1) * (batch, set_size, d_model) -> sum along set_size axis
        pooled = tf.reduce_sum(attn_weights * embeddings, axis=1) # Shape: (batch, d_model)
        
        return pooled #, attn_weights # Returning weights allows interpretability later


import time

class TimeHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.times = []

    def on_epoch_begin(self, epoch, logs={}):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, logs={}):
        epoch_time = time.time() - self.epoch_start_time
        self.times.append(epoch_time)
        print(f"\nEpoch {epoch+1} took: {epoch_time:.2f} seconds")

## Model evaluation code using from a few observations to all
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

def def_evaluation(y_true, y_pred, opt_thres):
    y_pred_flat = y_pred.reshape(-1) # Flatten once here
    return {'auc': roc_auc_score(y_true, y_pred_flat), 
            'accuracy': np.mean(y_true == (y_pred_flat > opt_thres)*1 ),
            'f1': f1_score(y_true, (y_pred_flat > opt_thres)*1),
            'precision': precision_score(y_true, (y_pred_flat > opt_thres)*1),
            'recall': recall_score(y_true, (y_pred_flat > opt_thres)*1)
            }

train_res = pd.DataFrame([])
test_res = pd.DataFrame([])
test_res_dict = {i: pd.DataFrame() for i in range(1, 7)}

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

for seed in range(100):
    # min_train, min_test, mask_train, mask_test, other_train, other_test, y_train, y_test = train_test_split(pa_day5_pa, pa_day5_mask, pa_df_cleaned_cohort4, y, test_size=0.2, random_state=seed, stratify = y)
    min_train, min_test, mask_train, mask_test, other_train, other_test, y_train, y_test = train_test_split(pa_min5_pa, pa_min5_mask, pa_df_cleaned_mat_cohort5, y.to_numpy(), test_size=0.2, random_state=seed, stratify = y)
    early_stopping = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.9, patience=5, min_lr=0.000001)

    # 2. Generate masked test sets dynamically
    masked_tests = {}
    for i in range(1, 7):
        temp_mask = mask_test.copy()
        temp_mask[:, i:] = 0
        masked_tests[i] = temp_mask
    
    set_input = Input(shape=input_shape, name="set_input")
    mask_input = Input(shape=(set_size,), dtype=tf.float32, name="mask_input")
    other_input = Input(shape=(pa_df_cleaned_cohort5.shape[1],), name = "other_input")
    
    simple_nn = build_feature_extractor()
    
    # Apply RNN to each element in the set
    encoded = TimeDistributed(simple_nn)(set_input)  # shape: (None, set_size, 1440)
    
    # pooled = MaskedAverage()([encoded, mask_input])
    pooled_embedding = MaskedGatedAttentionMILPooling(d_hidden=d_hidden)([encoded, mask_input]) # , weights 

    # Combine with other inputs and continue the DeepSet pipeline
    x = concatenate([pooled_embedding, other_input], axis=1)
    # x = Dense(4, activation='relu')(x) # make it comment
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid')(x)

    # model fitting
    model = Model(inputs=[set_input, mask_input, other_input], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics = ['accuracy'],
                  jit_compile=False    # <--- ADD THIS LINE
                  )
    model.fit(x={
            'set_input': min_train.astype(np.float32), 
            'mask_input': mask_train.astype(np.float32), 
            'other_input': other_train.astype(np.float32)},  
            y = y_train, batch_size=64, epochs=1000,
            validation_split = 0.2,
            callbacks=[early_stopping, reduce_lr, TimeHistory()],
            verbose = 0)


    # model evaluation
    pred_train = model.predict(x={'set_input': min_train.astype(np.float32), 'mask_input': mask_train.astype(np.float32), 'other_input': other_train.astype(np.float32)}, verbose=2)
    pred_test = model.predict(x={'set_input': min_test.astype(np.float32), 'mask_input': mask_test.astype(np.float32), 'other_input': other_test.astype(np.float32)}, verbose=2)
    
    # 4. Model evaluation - Masked predictions loop
    preds_masked = {}
    for i in range(1, 7):
        preds_masked[i] = model.predict(
            x={'set_input': min_test.astype(np.float32), 'mask_input': masked_tests[i].astype(np.float32), 'other_input': other_test.astype(np.float32)}, 
            verbose=2
        )
    pred_train = pred_train.reshape(-1)

    list_f1 = [f1_score(y_train, (pred_train > i / 1000).astype(int), zero_division=0) for i in range(1000)]
    best_idx = np.array(list_f1).argmax()
    opt_thres = max(best_idx/ 1000, 0)
        
    train_res = pd.concat([train_res, pd.DataFrame.from_dict(def_evaluation(y_train, pred_train, opt_thres), orient = 'index')], axis = 1)
    test_res = pd.concat([test_res, pd.DataFrame.from_dict(def_evaluation(y_test, pred_test, opt_thres), orient = 'index')], axis = 1)
    for i in range(1, 7):
        eval_df = pd.DataFrame.from_dict(def_evaluation(y_test, preds_masked[i], opt_thres), orient='index')
        test_res_dict[i] = pd.concat([test_res_dict[i], eval_df], axis=1)
    
    del model
    keras.backend.clear_session()

    if seed % 10 == 0: 
        print("===== ",seed, " repeats =====")

dfs_to_summarize = [train_res, test_res] + [test_res_dict[i] for i in range(1, 7)]
summary_df = pd.concat([df.agg(['mean', 'std'], axis=1) for df in dfs_to_summarize], axis=1)
summary_df

summary_df.to_csv(current_path + '~/Deepset_gated_cohort2_min_hidden'+str(d_hidden)+'_dropout10.csv')
