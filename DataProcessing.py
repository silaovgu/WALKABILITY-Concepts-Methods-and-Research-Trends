#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import warnings
import re
warnings.filterwarnings('ignore')


class DataMerger:
    """
    A class for reading, merging, preprocessing, and normalizing multiple datasets for journal and university evaluation.
    """

    def __init__(self, base_path, data_path, author_name):
        """
        Initializes the data processing pipeline.

        Parameters:
            base_path (str): The base directory to save processed data.
            data_path (str): The root directory containing USER DATA and ONTOLOGY folders.
            author_name (str): The name of the author (used to locate USER DATA/author_name).
        """
        self.base_path = base_path
        self.author_name = author_name
        self.user_data_path = os.path.join(data_path, "USER DATA", self.author_name)
        self.ontology_path = os.path.join(data_path, "ONTOLOGY")

    def feature_clean(self, df, feature):
        """
        Cleans the text data for journal titles.

        Parameters:
            df (pd.DataFrame): DataFrame containing text.
            feature (str): Column name to clean.

        Returns:
            pd.DataFrame: Updated DataFrame.
        """
        df[feature] = df[feature].str.lower()
        df[feature] = df[feature].apply(lambda x: re.sub(r"(@\w+|[^0-9A-Za-z \t])|(\w+:\/\/\S+)", " ", str(x)))
        return df

    def read_all_files(self):
        """
        Reads all files in the user data folder.

        Returns:
            pd.DataFrame: Merged DataFrame from CSV and Excel files.
        """
        combined_csv = pd.DataFrame()
        file_types = ['csv', 'xls', 'xlsx']
        for ext in file_types:
            all_filenames = glob.glob(os.path.join(self.user_data_path, f"*.{ext}"), recursive=True)
            if not all_filenames:
                print(f"No files found for the extension: {ext}")
            else:
                if ext in ['xls', 'xlsx']:
                    temp_df = pd.concat([pd.read_excel(f) for f in all_filenames])
                else:
                    temp_df = pd.concat([pd.read_csv(f) for f in all_filenames])
                combined_csv = pd.concat([combined_csv, temp_df])

        combined_csv.reset_index(inplace=True, drop=True)
        return combined_csv

    def read_external_datasets(self):
        """
        Reads Scopus, WoS, and University datasets.

        Returns:
            tuple: DataFrames for Scopus, WoS, and University rankings.
        """
        # --------------------------------------------------------------------------------------------------------
        #                                               Data preprocessing for journal evaluation
        #                                1- WOS data manipulation
        #                                2- Scopus data manipulation
        #                                3- University data manipulation
        # --------------------------------------------------------------------------------------------------------
        try:
            scopus = pd.read_csv(os.path.join(self.ontology_path, 'scimagojr 2022.csv'), sep=';')
            wos = pd.read_csv(os.path.join(self.ontology_path, 'wos-jcr 2022-June-28.csv'))
            univ = pd.read_excel(os.path.join(self.ontology_path, 'Rankings.xlsx'))
            return scopus, wos, univ
        except Exception as e:
            print(f"Error loading WoS data: {e}")
            return pd.DataFrame()
            
    def preprocess_wos(self, wos):
        """
        Cleans and processes WoS journal ranking data.

        Parameters:
            wos (pd.DataFrame): Raw WoS DataFrame.

        Returns:
            pd.DataFrame: Processed WoS DataFrame.
        """
        #####################################################################################
        #                                      IMPORTANT NOTE: INDEXES
        # the expected columns in the WOS data
        # 'SCIE', 'SSCI', 'AHCI', 'ESCI' and 'Source Title': Journal names 
        # Need to know: combined_csv can contain this information. Need to check the ccolumns. 
        # if so, no necessary to read the wos data 
        ########################################################################################
        wos['Index'] = (wos.loc[:, ['SCIE', 'SSCI', 'AHCI', 'ESCI']] != 0).idxmax(1)
        dict_endex = {'SCIE': 1, 'ESCI': 0.75, 'AHCI': 1, 'SSCI': 1}
        wos['score_index'] = wos['Index'].map(dict_endex)
        wos = self.feature_clean(wos, 'Title')
        #print(wos.head(10))
        return wos

    def preprocess_scopus(self, scopus):
        """
        Cleans and processes Scopus journal ranking data.

        Parameters:
            scopus (pd.DataFrame): Raw Scopus DataFrame.

        Returns:
            pd.DataFrame: Processed Scopus DataFrame.
        """
        ##############################################################################
        #                            IMPORTANT NOTE: Journal Information
        # 'Title', 'ISSN', 'EISSN', 'Publisher', 'Journal Citation Reports (JCR) 2020', 'Total Cites', 'Journal Impact Factor',
        # If possible get 'CiteScore' 'SNIP','SJR''Scopus Sub-Subject Area','Percentile'RANK','Rank Out Of','Quartile' information : 
        # see https://drive.google.com/open?id=1JXKQW4PcDtiySjLcIKaxvnY4yniRQrZe&usp=drive_fs
        # If NOT possible, get the information from SJR containing 'SJR', 'SJR Best Quartile','H index','Total Cites (3years)','	Cites / Doc. (2years)','Categories','Areas'
        ##################################################################################
        scopus = scopus[['Title', 'SJR Best Quartile', 'H index', 'Country', 'Region', 'Categories', 'Areas']]
        scopus = self.feature_clean(scopus, 'Title')
        #print(scopus.head(10))
        return scopus

    def preprocess_university_rankings(self, univ):
        """
        Maps university rankings to normalized scores.

        Parameters:
            univ (pd.DataFrame): University ranking DataFrame.

        Returns:
            pd.DataFrame: Updated university ranking DataFrame.
        """
        ######################################################################################
        #                                      IMPORTANT NOTE: Affiliations
        # possible url getting info:
        # 1- https://www.timeshighereducation.com/world-university-rankings/latest/world-ranking#!/length/25/sort_by/rank/sort_order/asc/cols/scores (IF POSSIBLE LET's USE IT)
        # 2- https://roundranking.com/ranking/world-university-rankings.html#world-2024 (OURS)
        ##########################################################################################
        # Univerties categorical to numerical
        rank_map = {
            'Diamond League': 1, 'Golden League': 0.95, 'Silver League': 0.90,
            'Bronze League': 0.85, 'Copper League': 0.80, 'World League': 0.75
        }
        univ['norm_score'] = univ['League'].map(rank_map)
        #print(univ.tail(10))
        return univ

    def merge_datasets(self, combined_csv, scopus, wos, univ):
        """
        Merges Scopus, WoS, and University rankings with the main dataset.

        Parameters:
            df (pd.DataFrame): Main dataset.
            scopus (pd.DataFrame): Scopus data.
            wos (pd.DataFrame): WoS data.
            univ (pd.DataFrame): University rankings.

        Returns:
            pd.DataFrame: Merged DataFrame.
        """
        """
        Merge journal score data from WoS and Scopus with the combined user data.
        """
        # Normalize journal names in Scopus and WoS
        scopus['Title'] = scopus['Title'].str.strip().str.lower()
        wos['Title'] = wos['Title'].str.strip().str.lower()
        combined_csv['Source Title'] =  combined_csv['Source Title'].str.strip().str.lower()

        # Loop through unique journal names in combined_csv and merge scores
        for journal_name in combined_csv['Source Title'].unique():
            # WoS matching
            wos_match = wos[wos['Title'] == journal_name]
            if not wos_match.empty:
                score_index_value = wos_match['score_index'].iloc[0]
                combined_csv.loc[combined_csv['Source Title'] == journal_name, 'score_index'] = score_index_value
            else:
                combined_csv.loc[combined_csv['Source Title'] == journal_name, 'score_index'] = 0

            # Scopus matching
            scopus_match = scopus[scopus['Title'] == journal_name]
            if scopus_match.empty or scopus_match['SJR Best Quartile'].str.contains('-').any():
                combined_csv.loc[
                    combined_csv['Source Title'] == journal_name,
                    ['SJR Best Quartile', 'H index', 'Categories', 'Areas']
                ] = [0, 0, 0, 0]
            else:
                value = scopus_match[['SJR Best Quartile', 'H index', 'Categories', 'Areas']].iloc[0]
                combined_csv.loc[
                    combined_csv['Source Title'] == journal_name,
                    ['SJR Best Quartile', 'H index', 'Categories', 'Areas']
                ] = value.values
                
        # Map quartile values to numerical scores and adjust based on score_index.
        quar_endex = {'Q1': 1, 'Q2': 0.75, 'Q3': 0.50, 'Q4': 0.25, 0: 0.10}
        combined_csv['New Quartile'] = combined_csv['SJR Best Quartile'].map(quar_endex)
        combined_csv.loc[combined_csv['score_index'] == 0.5, 'New Quartile'] = 0.20
        print("Mapped quartile scores--done!")
        
        print('Processing the university contribution...')
        # Fill missing affiliations
        combined_csv['Affiliations'] = combined_csv['Affiliations'].fillna('none')
        combined_csv['Affiliation_list'] = combined_csv['Affiliations'].str.split('; ')

        # Create a normalized score column for universities
        dict_rank = {
            'Diamond League': 1,
            'Golden League': 0.95,
            'Silver League': 0.90,
            'Bronze League': 0.85,
            'Copper League': 0.80,
            'World League': 0.75
        }
        univ['norm_score'] = univ['League'].map(dict_rank)

        def calculate_univ_score(affiliation_list):
            row_scores = []
            for aff in affiliation_list:
                matching_univ = univ[univ['University'] == aff]
                if len(matching_univ) > 0:
                    row_scores.append(matching_univ['norm_score'].iloc[0])
                else:
                    row_scores.append(0.50)  # default score if no match
            return np.mean(row_scores)

        combined_csv['univ_cont'] = combined_csv['Affiliation_list'].apply(calculate_univ_score)
        print("Calculated university scores!")
        return combined_csv   
    
    def save_combined_data(self, combined_csv, filename='combined_data.xlsx'):
        """
        Save the merged and processed data to an Excel file.
        """
        saving_path = os.path.join(self.base_path, filename)
        print(f"Saving file to: {saving_path}")
        print(f"Directory exists: {os.path.exists(self.base_path)}")
        try:
            combined_csv.to_excel(saving_path, index=False)
            print("File saved successfully!")
        except Exception as e:
            print(f"Error occurred while saving the file: {e}")


class DataConcatenator:
    """
    A class to read, merge, preprocess, and normalize CSV files for trend analysis.
    """

    def __init__(self, base_path):
        """
        Initializes the data concatenation and preprocessing pipeline.

        Parameters:
            base_path (str): The base directory containing imported files.
            saving_path (str): Directory where processed files will be saved.
        """
        self.base_path = base_path
        self.saving_path = base_path
        
        # Ensure the saving directories exist
        self._create_directories([self.saving_path])

    def _create_directories(self, directories):
        """Creates directories if they do not exist."""
        for directory in directories:
            try:
                os.makedirs(directory, exist_ok=True)
                print(f"Directory created or already exists: {directory}")
            except Exception as e:
                print(f"Error creating directory: {e}")

    def load_data(self, filename):
        """
        Loads data from an Excel file.

        Parameters:
            filename (str): The filename to load.

        Returns:
            pd.DataFrame: Loaded DataFrame.
        """
        file_path = os.path.join(self.base_path, filename)
        try:
            return pd.read_excel(file_path)
        except Exception as e:
            print(f"Error loading file: {e}")
            return None

    def preprocess_data(self, df):
        """
        Preprocesses the dataset: language filtering, deduplication, and data selection.

        Parameters:
            df (pd.DataFrame): Raw input DataFrame.

        Returns:
            pd.DataFrame: Preprocessed DataFrame.
        """
        print("Preprocessing raw data...")

        # Convert text columns to lowercase
        df['Article Title'] = df['Article Title'].str.lower()
        df['Language'] = df['Language'].str.lower()

        # Remove duplicates based on the article title
        df = df.drop_duplicates(subset='Article Title')

        # Select only English articles
        df = df[df['Language'] == 'english']

        # Filter for journal & conference articles
        df = df[(df['Publication Type'] == 'J') | (df['Publication Type'] == 'C')]

        # Exclude retracted papers
        df = df[(df['Document Type'].str.contains('Article')) | 
                (df['Document Type'].str.contains('Proceedings Paper')) & 
                ~(df['Document Type'].str.contains('Retracted'))]

        # Remove reviews
        df = df[~df['Article Title'].str.contains('review', case=False)]
        df.reset_index(inplace=True, drop=True)

        print("Preprocessing completed.")
        return df

    def feature_selection(self, df):
        """
        Selects important features for further analysis.

        Parameters:
            df (pd.DataFrame): Preprocessed DataFrame.

        Returns:
            pd.DataFrame: DataFrame with selected features.
        """
        print("Selecting important features...")

        selected_features = [
            'Article Title', 'Source Title', 'Conference Title', 'Abstract', 'Author Keywords',
            'Keywords Plus', 'Affiliations', 'Cited Reference Count', 'Times Cited, WoS Core', 
            'Times Cited, All Databases', 'Publication Year', 'DOI', 'DOI Link', 'WoS Categories', 
            'Research Areas', 'univ_cont', 'SJR Best Quartile', 'H index', 'Categories', 
            'Areas', 'score_index', 'New Quartile', 'Date of Export'
        ]
        
        df = df[selected_features]
        print("Feature selection completed.")
        return df

    def manage_missing_values(self, df):
        """
        Handles missing values in key columns.

        Parameters:
            df (pd.DataFrame): DataFrame with selected features.

        Returns:
            pd.DataFrame: DataFrame with missing values handled.
        """
        print("Handling missing values...")

        df[['Conference Title', 'DOI', 'DOI Link']] = df[['Conference Title', 'DOI', 'DOI Link']].fillna(" ")
        df['Author Keywords'] = df['Author Keywords'].fillna(" ")
        df['Keywords Plus'] = df['Keywords Plus'].fillna(" ")

        # Merge author keywords and keyword plus
        df['All_Keywords'] = df['Author Keywords'].combine_first(df['Keywords Plus'])

        # Fill missing publication years using Early Access Date
        for ind in df[df['Publication Year'].isna()].index:
            if pd.notnull(df.loc[ind, 'Early Access Date']):
                df.loc[ind, 'Publication Year'] = pd.to_datetime(df.loc[ind, 'Early Access Date']).year

        # Drop rows with missing key values
        df.dropna(subset=['All_Keywords', 'Abstract'], inplace=True)

        print("Missing values handled.")
        return df

    def calculate_citations_per_year(self, df):
        """
        Calculates the number of citations per year.

        Parameters:
            df (pd.DataFrame): DataFrame with publication year information.

        Returns:
            pd.DataFrame: Updated DataFrame with citation rates.
        """
        print("Calculating citations per year...")

        df['Publication Year'] = pd.to_datetime(df['Publication Year'], format='%Y')
        df['year of export'] = pd.DatetimeIndex(df['Date of Export']).year
        df['year of publish'] = pd.DatetimeIndex(df['Publication Year']).year

        # Calculate citations per year for WoS and All Databases
        df['Times Cited_per(WOS)'] = df.apply(
            lambda row: abs(row['Times Cited, WoS Core'] / (row['year of export'] - row['year of publish'])) 
            if row['year of export'] != row['year of publish'] else row['Times Cited, WoS Core'], axis=1
        )

        df['Times Cited_per(ALL)'] = df.apply(
            lambda row: abs(row['Times Cited, All Databases'] / (row['year of export'] - row['year of publish'])) 
            if row['year of export'] != row['year of publish'] else row['Times Cited, All Databases'], axis=1
        )

        print("Citations per year calculated.")
        return df

    def normalize_data(self, df):
        """
        Normalizes numerical features using Min-Max scaling.

        Parameters:
            df (pd.DataFrame): DataFrame with numerical columns.

        Returns:
            pd.DataFrame: Normalized DataFrame.
        """
        print("Normalizing data...")

        scaler = MinMaxScaler(feature_range=(0, 1))
        numerical_columns = ['univ_cont', 'H index', 'score_index', 'New Quartile', 
                             'Times Cited_per(WOS)', 'Times Cited_per(ALL)']
        
        df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

        print("Data normalization completed.")
        return df

    def save_data(self, df, filename="NORMALIZED_DATASET_LAST.xlsx"):
        """
        Saves the processed DataFrame to an Excel file.

        Parameters:
            df (pd.DataFrame): The DataFrame to save.
            filename (str, optional): Output filename. Defaults to 'NORMALIZED_DATASET_LAST.xlsx'.
        """
        saving_path = os.path.join(self.saving_path, filename)
        if not df.empty:
            try:
                df.to_excel(saving_path, index=False)
                print(f"File saved successfully: {saving_path}")
            except Exception as e:
                print(f"Error saving file: {e}")
        else:
            print("DataFrame is empty. No file was saved.")

