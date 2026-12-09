#!/usr/bin/env python
# coding: utf-8

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from datetime import datetime
from traditional_topic_modeling import TopicModelingVectorizer
from keras.models import Model
from keras.layers import Input, Dense
from sklearn.model_selection import train_test_split


class Autoencoder:
    """Autoencoder for dimensionality reduction."""
    def __init__(self, latent_dim=32, activation='relu', epochs=200, batch_size=128):
        self.latent_dim = latent_dim
        self.activation = activation
        self.epochs = epochs
        self.batch_size = batch_size
        self.autoencoder = None
        self.encoder = None

    def _compile(self, input_dim):
        input_vec = Input(shape=(input_dim,))
        encoded = Dense(self.latent_dim, activation=self.activation)(input_vec)
        decoded = Dense(input_dim, activation=self.activation)(encoded)
        self.autoencoder = Model(input_vec, decoded)
        self.encoder = Model(input_vec, encoded)
        self.autoencoder.compile(optimizer='adam', loss='mean_absolute_error')

    def fit(self, X):
        if self.autoencoder is None:
            self._compile(X.shape[1])
        X_train, X_test = train_test_split(X, test_size=0.2)
        self.autoencoder.fit(X_train, X_train, epochs=self.epochs, batch_size=self.batch_size,
                             shuffle=True, validation_data=(X_test, X_test), verbose=0)


class BERTopic_NewModel:
    def __init__(self, model_name="bert-base-uncased", method="BERT", num_topics=10, gamma=0.5, device="cpu"):
        """
        BERTopic-based model that integrates LSA, LDA, and NMF with BERT embeddings.

        Args:
            model_name (str): Name of the pre-trained BERT model.
            method (str): Topic modeling method ('BERT', 'SCIBERT', 'LSA_BERT', etc.).
            num_topics (int): Number of topics for LDA/LSA/NMF.
            gamma (float): Weighting factor for topic model embeddings.
            device (str): "cpu" or "cuda".
        """
        valid_methods = {
            'BERT', 'SCIBERT', 'LDA_BERT', 'NMF_BERT', 'LSA_BERT',
            'LDA_SCIBERT', 'NMF_SCIBERT', 'LSA_SCIBERT'
        }
        if method not in valid_methods:
            raise ValueError(f" Invalid method: {method}. Choose from {valid_methods}")

        self.device = device
        self.num_topics = num_topics
        self.gamma = gamma
        self.method = method
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.vec = {}  # Stores vectorized outputs
        self.tmv = None  # Instance of TopicModelingVectorizer
        self.text_column = None
        self.token_column = None

    def load_data(self, df, text_column="keywords_to_text", token_column="parsed_token_keywords"):
        """Loads and prepares the data for BERTopic modeling."""
        print(f" Loading & processing data from columns: '{text_column}' (text), '{token_column}' (tokens) ...")
        self.text_column = text_column
        self.token_column = token_column
        self.tmv = TopicModelingVectorizer(df, text_column=token_column)

        #  Debugging & Validation
        print(" Checking parsed token keywords...")
        print(df[token_column].head())  # Check first few rows of token data
        print(f"Total valid token entries: {df[token_column].apply(lambda x: isinstance(x, list) and len(x) > 0).sum()}")

        # Attempt to prepare the corpus
        try:
            self.dict, self.corpus, self.processed_text = self.tmv.prepare_corpus()
            print(" Corpus prepared successfully!")
        except Exception as e:
            print(f" Error while preparing corpus: {e}")
            raise ValueError("Corpus preparation failed.")

    def vectorize(self, df, method=None):
        """Vectorizes input text using the specified method."""
        method = method or self.method
        print(f" Running vectorization for {method}...")

        if method in {'BERT', 'SCIBERT'}:
            sentences = df[self.text_column].astype(str).tolist()
            encoded_inputs = self.tokenizer(sentences, padding=True, truncation=True,
                                            max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**encoded_inputs, output_hidden_states=True)
            return outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        # LDA, LSA, or NMF for topic modeling (token-based)
        elif method in {'LDA_BERT', 'LSA_BERT', 'NMF_BERT', 'LDA_SCIBERT', 'LSA_SCIBERT', 'NMF_SCIBERT'}:
            if not self.tmv.dictionary or not self.tmv.corpus:
                raise ValueError(" Corpus not prepared! Run `prepare_corpus()` before topic modeling.")
                 # Convert `vec_topic` properly, handling list of lists issue
            try:
                _, _, vec_topic = self.tmv.train_lda(self.num_topics) if method.startswith('LDA') else \
                                  self.tmv.train_lsa(self.num_topics) if method.startswith('LSA') else \
                                  self.tmv.train_nmf(self.num_topics)

                #  Convert vec_topic to a proper NumPy array
                if isinstance(vec_topic, list):
                    vec_topic = [np.array(v) if isinstance(v, list) else np.array([v]) for v in vec_topic]

                #  Ensure consistent shape by padding shorter rows with zeros
                max_topics = max(len(v) for v in vec_topic)
                vec_topic = np.array([np.pad(v, (0, max_topics - len(v)), 'constant') for v in vec_topic], dtype=np.float32)

                print(f" Reshaped vec_topic: {vec_topic.shape}")  

                vec_bert = self.vectorize(df, method='SCIBERT' if 'SCIBERT' in method else 'BERT')

                # Debugging statements
                print(f" Dataset: {df.shape}")  
                print(f" vec_topic type: {type(vec_topic)}, shape: {vec_topic.shape}")
                print(f" vec_bert type: {type(vec_bert)}, shape: {vec_bert.shape}")
                print(f"gamma: {self.gamma}")

                return np.c_[vec_topic * self.gamma, vec_bert] 

            except Exception as e:
                print(f" Error processing vec_topic: {e}")
                raise ValueError("vec_topic has inconsistent structure!")
        else:
            raise ValueError(f" Invalid vectorization method: {method}")


    def fit(self, df, text_column="keywords_to_text", token_column="parsed_token_keywords"):
        """Trains the model and stores vectorized outputs."""
        print(f"\n Fitting BERTopic model using {self.method}...\n")

        self.load_data(df, text_column, token_column)
        vectorized_output = self.vectorize(df)

        if vectorized_output is None:
            raise ValueError(f" Vectorization failed for {self.method}.")

        self.vec[self.method] = vectorized_output
        print(f" Model fitted for {self.method}. Vector shape: {vectorized_output.shape}")

        return vectorized_output
