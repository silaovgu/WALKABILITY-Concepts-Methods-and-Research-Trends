#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.tag import pos_tag
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import OrderedDict
import datetime
import warnings
from itertools import chain  # Import for flattening lists
warnings.filterwarnings('ignore')

class TextPreprocessor:
    """
    A class for reading, preprocessing, and analyzing textual data.
    """

    def __init__(self, saving_path, key_area, extra_stopwords=None):
        """
        Initializes the DataPreprocessor object.

        Parameters:
            base_path (str): The base directory containing the data.
            saving_path (str): Directory where processed files will be saved.
            key_area (str): Thematic area to define dynamic stopwords.
            extra_stopwords (list, optional): Additional stopwords to remove.
        """
        self.saving_path = saving_path
        self.key_area = key_area
        self.stop_words = self.get_stop_words(extra_stopwords)

    def load_data(self, filename):
        """
        Loads data from an Excel file.

        Parameters:
            filename (str): The filename to load.

        Returns:
            pd.DataFrame: Loaded DataFrame.
        """
        file_path = os.path.join(self.saving_path, filename)
        try:
            return pd.read_excel(file_path)
        except Exception as e:
            print(f"Error loading file: {e}")
            return None

    def split_data_into_years(self, data, year=None):
        """
        Filters and saves data based on the 'year of publish' column.

        Parameters:
            data (pd.DataFrame): DataFrame to filter.
            year (int, optional): Year threshold for filtering.

        Returns:
            pd.DataFrame: Filtered DataFrame.
        """
        if 'year of publish' not in data.columns:
            raise ValueError("The DataFrame must contain a 'year of publish' column.")

        if year:
            filtered_df = data[data['year of publish'] >= year]
            output_filename = f'text_mined_{datetime.datetime.now().year - year}_years.xlsx'
        else:
            filtered_df = data
            output_filename = 'text_mined_all_years.xlsx'

        save_path = os.path.join(self.saving_path, output_filename)
        if not filtered_df.empty:
            try:
                filtered_df.to_excel(save_path, index=False)
                print(f"File saved: {output_filename}")
            except Exception as e:
                print(f"Error saving file: {e}")
        return filtered_df
    
    def get_stop_words(self, extra_stopwords=None):
        """
        Generates a dynamic stopword list based on user input.

        Parameters:
            list_added (list, optional): Extra words to remove.

        Returns:
            list: The updated stopword list.
        """
        key_area_tokens = self.key_area.lower().split()
        """
        Generates a dynamic stopword list based on user input.
        """
        # Default words that are commonly unimportant
        default_list = [
           "use", "analysis", "system", "systems", "method", "methods", 
                "solution", "problem", "model", "data", "variable", "study",
                "article", "current", "result", "results",  'solutions',
                "analyses", "research","researches", "studies", "variables",
                "studies"
        ]

        # Combine NLTK stopwords + key area tokens + default list
        stopword_list = stopwords.words("english") + key_area_tokens + default_list

        if extra_stopwords:
            stopword_list += extra_stopwords

        return list(set(stopword_list))  # Remove duplicates

    def clean_text(self, df, text_field, new_text_field_name):
        """
        Cleans text by removing special characters, numbers, and converting to lowercase.

        Parameters:
            df (pd.DataFrame): The input DataFrame.
            text_field (str): The column name containing the text to be cleaned.
            new_text_field_name (str): The name of the new column to store cleaned text.

        Returns:
            pd.DataFrame: The DataFrame with the new cleaned text column.
        """
        df[new_text_field_name] = df[text_field].str.lower()
        df[new_text_field_name] = df[new_text_field_name].apply(
            lambda elem: re.sub(r"(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)|^rt|http.+?", " ", str(elem))
        )
        df[new_text_field_name] = df[new_text_field_name].apply(lambda elem: re.sub(r"\d+", " ", str(elem)))
        return df
    def plot_20_most_common_words(self, text, visualize=False, threshold_ratio=None):
        """
        Plots the 20 most common words in a given text dataset.

        Parameters:
            text (list): A list of text data.
            visualize (bool): Whether to visualize the plot.

        Returns:
            list: A list of tuples containing the 20 most common words and their counts.
        """
        text = [t for t in text if t.strip()]  # Remove empty strings

        if not text:  # If text is empty after filtering, return empty lists
            print("Warning: No valid words left for analysis. Skipping common words analysis.")
            return [], []

        count_vectorizer = CountVectorizer(stop_words="english")
        count_data = count_vectorizer.fit_transform(text)
        words = count_vectorizer.get_feature_names_out()
        total_counts = np.array(count_data.sum(axis=0)).flatten()

        count_dict = sorted(zip(words, total_counts), key=lambda x: x[1], reverse=True)[:20]
        
        """# Calculate the ratio of counts for threshold-based exclusions
        if threshold_ratio is not None:
            word_freq_df["ratio"] = word_freq_df["counts"] / word_freq_df["counts"].max()
            exclusion_new = word_freq_df[word_freq_df["ratio"] >= threshold_ratio]["words"].values
        else:
            exclusion_new = []
             """
        
        # Skip plotting if visualize=False
        if visualize and count_dict:
            plt.figure(figsize=(12, 8))
            plt.bar([w[0] for w in count_dict], [w[1] for w in count_dict], color="green")
            plt.xticks(rotation=90)
            plt.xlabel("Words")
            plt.ylabel("Counts")
            plt.title("20 Most Common Words")
            plt.show()

        return count_dict, [w[0] for w in count_dict]  # Return words as stopwords

    def word_filter(self, text):
        """
        Filters words by removing verbs based on POS tagging.

        Parameters:
            text (list): Tokenized words (a single list of words).

        Returns:
            list: Filtered words.
        """
        if isinstance(text, list) and all(isinstance(i, list) for i in text):
            # Flatten list if text is a list of lists
            text = list(chain.from_iterable(text))

        return [word for word, tag in pos_tag(text) if tag not in ["V", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]]


    def sentence_level_noiseclean(self, s):
        """
        Cleans sentence-level noise including punctuation, excess spaces, and common irrelevant words.

        Parameters:
            s (str): Input text.

        Returns:
            str: Cleaned text.
        """
        # Normalization 1: Insert a period between lowercase and uppercase transitions
        s = re.sub(r'([a-z])([A-Z])', r'\1. \2', s)
        # Normalization 2: Convert to lowercase
        s = s.lower()
        # Normalization 3: Replace '>' and '<' with a space
        s = re.sub(r'>|<', ' ', s)
        # Normalization 4: Reduce letter repetitions (if more than 2)
        s = re.sub(r'([a-z])\1{2,}', r'\1', s)
        # Normalization 5: Reduce non-word repetitions (if more than 1)
        s = re.sub(r'([\W+])\1{1,}', r'\1', s)
        # Normalization 6: Replace '*' as a delimiter
        s = re.sub(r'\*|\W\*|\*\W', '. ', s)
        # Normalization 7: Remove text inside parentheses
        s = re.sub(r'\(.*?\)', '', s)
        # Normalization 8: Remove numbers
        s = re.sub(r'[0-9]+', '', s)
        # Normalization 9: Remove unnecessary punctuation
        s = re.sub(r'\W+?\.', '.', s)
        # Normalization 10: Ensure proper spacing after punctuation
        s = re.sub(r'(\.|\?|!)(\w)', r'\1 \2', s)
        # Normalization 11: Remove specific noise text
        s = re.sub(r'product received for free[.| ]', ' ', s, flags=re.IGNORECASE)
        # Normalization 12: Reduce phrase repetition
        s = re.sub(r'(.{2,}?)\1{1,}', r'\1', s)
        # Normalization 13: Replace excessive punctuation (e.g., '..', '--', ',,') with a single space
        s = re.sub(r'[\.,\-:;!?=]+', ' ', s)
        # Normalization 14: Remove slashes (/)
        s = re.sub(r'\/+', ' ', s)  # Replace `/` or `//` with a space
        # Custom 1: Remove percent signs
        s = s.replace('%', '')
        # Custom 2: Remove single letters (excluding "a" and "i")
        s = re.sub(r'\b[b-hj-z]\b', '', s)  # Removes single letters except 'a' and 'i'
        # Custom 3.1: Remove specific sentences (e.g., "elsevier")
        s = re.sub(r'\b(c)elsevier\b', '', s, flags=re.IGNORECASE)
        # Custom 3.2: Remove specific sentences (e.g., "springer")
        s = re.sub(r'\b(c)springer\b', '', s, flags=re.IGNORECASE)
        # Custom 3.3: Remove specific sentences (e.g., "emerald")
        s = re.sub(r'\b(c)emerald\b', '', s, flags=re.IGNORECASE)
        # Custom 3.4: Remove specific sentences (e.g., "springer")
        s = re.sub(r'\b(c)publishing\b', '', s, flags=re.IGNORECASE)
        # Custom 4: Remove specific sentences (e.g., "ltd")
        s = re.sub(r'\bltd\b', '', s, flags=re.IGNORECASE) 
        # Custom 5: Remove specific sentences (e.g., "rights")
        s = re.sub(r'\brights\b', '', s, flags=re.IGNORECASE)
        # Final Cleanup: Remove extra spaces
        s = re.sub(r'\s+', ' ', s).strip()
        return s
    
    def abstract_level_clean(self,s):
        sentence = self.sentence_level_noiseclean(s)
        token_list = word_tokenize(sentence)
        filtered_words = self.word_filter(token_list)
        new_filter=[w for w in filtered_words if not w.lower() in self.stop_words]
        s=' '.join(new_filter)
        s=re.sub(r"\d+", " ", str(s))
        return s
    
    def remove_stopwords(self, tokens):
        """
        Removes stopwords from a list of tokens.

        Parameters:
            tokens (list): A list of words.

        Returns:
            list: A list of tokens without stopwords.
        """
        return [word for word in tokens if word.lower().strip() not in self.stop_words]

    def preprocess(self, df, visualize=None, thres_ratio=None, saving_path=None):
        """
        Preprocess the data.

        Parameters:
            df (pd.DataFrame): DataFrame to be processed.
            visualize (bool, optional): Whether to visualize the word frequency plot.
            thres_ratio (float, optional): The ratio for identifying the most frequent words.

        Returns:
            tuple: Processed DataFrame and word frequency analysis.
        """
        print(" Preprocessing raw texts...")

        # Text Cleaning
        df = self.clean_text(df, "Article Title", "Article Title_clean")
        df = self.clean_text(df, "All_Keywords", "Keywords_clean")

        # Tokenization
        df['Article_title_tokens'] = df['Article Title_clean'].apply(word_tokenize)
        df['Keywords_tokens'] = df['Keywords_clean'].apply(word_tokenize)

        # Initial Stopword Removal ( Fixed to return flat lists)
        df['Keywords_tokens'] = df['Keywords_tokens'].apply(self.remove_stopwords)
        df['Article_title_tokens'] = df['Article_title_tokens'].apply(self.remove_stopwords)

        # Filter words using POS tagging
        df['Keywords_filtered'] = df['Keywords_tokens'].apply(self.word_filter)
        df['Article_title_filtered'] = df['Article_title_tokens'].apply(self.word_filter)

        # Combine tokens from Article Title and Keywords
        df["Total"] = df.apply(
            lambda row: list(OrderedDict.fromkeys(row['Keywords_filtered'] + row['Article_title_filtered'])), axis=1
        )

        # Ensure 'Total' is not empty before passing to plot_20_most_common_words
        df["Total"] = df["Total"].apply(lambda x: " ".join(x) if x else "empty_doc")

        # Identify Most Common Words
        dominant_sbjcts, exc_words = self.plot_20_most_common_words(df["Total"], visualize, thres_ratio)

        # Normalize and Extend Stopwords **Before Filtering**
        self.stop_words_extended = set(word.lower().strip() for word in (self.stop_words + exc_words))

        # Apply Final Stopword Removal
        df['Keywords_filtered'] = df['Keywords_filtered'].apply(self.remove_stopwords)
        df['Article_title_filtered'] = df['Article_title_filtered'].apply(self.remove_stopwords)

        # Recombine Keywords and Article Titles after stopword filtering
        df["title_keywords_filtered_token"] = df.apply(
            lambda row: list(OrderedDict.fromkeys(row['Keywords_filtered'] + row['Article_title_filtered'])), axis=1
        )

        # Convert Keywords to Text
        df['title_keywords_texts'] = df['title_keywords_filtered_token'].apply(lambda row: self.join_elements(row))

        # Abstract Cleaning
        df['Abstract_filtered'] = df['Abstract'].apply(
            lambda row: row.replace(' .', '.').replace("( ", "(").replace(" )", ")")
        )

        df['Abstract_filtered'] = df['Abstract_filtered'].apply(
            lambda row: self.abstract_level_clean(row)
        )

        # Tokenize Abstract
        df['abstract_filtered_token'] = df['Abstract_filtered'].apply(
            lambda row: self.word_filter(word_tokenize(row))
        )

        # Final Stopword Removal on Abstract
        df['abstract_filtered_token'] = df['abstract_filtered_token'].apply(self.remove_stopwords)

        # Ensure Tokens Contain Only Words (No Numbers, No Special Characters)
        df['abstract_filtered_token'] = df['abstract_filtered_token'].apply(
            lambda x: [word for word in x if word.isalpha()]
        )

        # Convert Abstract Tokens to Text
        df['abstract_texts'] = df['abstract_filtered_token'].apply(lambda row: self.join_elements(row))

        print(" Preprocessed raw texts!")
        return df, dominant_sbjcts, exc_words, self.stop_words_extended



    def join_elements(self,set_obj):
        """
        Joins elements of a set into a clean string.

        Parameters:
            set_obj (iterable): An iterable of strings.

        Returns:
            str: A cleaned, joined string.
        """
        return re.sub(r"(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)|^rt|http.+?", "", " ".join(set_obj))

    def save_preprocessed_data(self, df, filename="Preprocessed_data.xlsx"):     
        """Saves the processed DataFrame to an Excel file."""
        save_path = os.path.join(self.saving_path, filename)
        if not df.empty:
            try:
                df.to_excel(save_path, index=False)
                print(f"File saved: {filename}")
            except Exception as e:
                print(f"Error saving file: {e}")
        else:
            print("DataFrame is empty. No file was saved.")

