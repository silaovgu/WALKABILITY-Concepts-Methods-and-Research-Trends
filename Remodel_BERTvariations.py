#-----------------------------------------------------------------------------------
# Import libraries for Retraining BERT model
#------------------------------------------------
import os
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
import shutil
import logging
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

#------------------------------------------------------------------------------------------
#                              RETRAIN BERT MODEL
#-----------------------------------------------------------------------------------------
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA device found")


#-----------------------------------------------------------------------------------
class BERTFineTuner:
    def __init__(self,
                name_dir="./BERT_finetuned",
                name_save="BERT_with_new_vocab",
                bert_type_model_name="bert-base-uncased",
                text_to_retrained=None,
                token_general=None,
                file_path="new_corpus_added_bert.txt",
                num_epochs=5,
                num_batches=8,
                steps_saved=10_000,
                tot_limit=2,
            ):
        self.name_dir = name_dir
        self.name_save = name_save
        self.bert_type_model_name = bert_type_model_name

        self.text_to_retrained = text_to_retrained.tolist() if isinstance(text_to_retrained, pd.Series) else (text_to_retrained or [])

        self.token_general = token_general.tolist() if isinstance(token_general, pd.Series) else (token_general or [])

        self.file_path = file_path
        self.num_epochs = num_epochs
        self.num_batches = num_batches
        self.steps_saved = steps_saved
        self.tot_limit = tot_limit

        # Flatten and deduplicate tokens
        self.token_general_flat = list(set([token for sublist in self.token_general for token in sublist]))

        # Initialize tokenizer and model
        self.tokenizer = None
        self.model = None

    def preprocess_and_save_corpus(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            for doc in self.text_to_retrained:
                processed_doc = self.sentence_noiseclean(doc)
                file.write(processed_doc + "\n")  # Write each document on a new line

    @staticmethod
    def sentence_noiseclean(text):
        # Implement your noise-cleaning logic here
        return text.strip()

    def add_tokens_and_save_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.bert_type_model_name)
        num_added_tokens = self.tokenizer.add_tokens(self.token_general_flat)
        print(f"Added {num_added_tokens} new tokens.")
        self.tokenizer.save_pretrained(self.name_save)

    def load_and_resize_model(self):
        self.model = AutoModelForMaskedLM.from_pretrained(self.bert_type_model_name).to('cuda')  # Move to GPU
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.save_pretrained(self.name_save)

    def create_dataset(self):
        with open(self.file_path, "r", encoding="utf-8") as file:
            lines = file.readlines()

        tokenized_inputs = self.tokenizer.batch_encode_plus(
            lines,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        # Create a custom PyTorch Dataset
        class CustomDataset(Dataset):
            def __init__(self, input_ids, attention_mask):
                self.input_ids = input_ids
                self.attention_mask = attention_mask

            def __len__(self):
                return len(self.input_ids)

            def __getitem__(self, idx):
                return {
                    "input_ids": self.input_ids[idx],
                    "attention_mask": self.attention_mask[idx],
                }

        return CustomDataset(
            input_ids=tokenized_inputs["input_ids"],
            attention_mask=tokenized_inputs["attention_mask"]
        )

    
    def train_model(self):
        # Setup logging
        logging.basicConfig(level=logging.DEBUG)

        # Prepare dataset and data collator
        custom_dataset = self.create_dataset()
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=0.20,
        )

        # Ensure TensorBoard log directory is clean and valid
        log_dir = os.path.abspath("./tensorboard_logs")
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir)

        # Training arguments (Fixed logging_dir)
        training_args = TrainingArguments(
            output_dir=self.name_dir,
            overwrite_output_dir=True,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.num_batches,
            save_steps=self.steps_saved,
            save_total_limit=self.tot_limit,
            logging_dir=log_dir,  #  Fixed logging path
            logging_steps=500
        )

        # Debug and train
        try:
            trainer = Trainer(
                model=self.model,
                args=training_args,
                data_collator=data_collator,
                train_dataset=custom_dataset,
            )
            trainer.train()
        except UnicodeDecodeError as e:
            logging.error(f"UnicodeDecodeError encountered: {e}")
            raise

        # Save the fine-tuned model and tokenizer
        self.model.save_pretrained(self.name_dir)
        self.tokenizer.save_pretrained(self.name_save)
   
    def fine_tune_bert(self):
        self.preprocess_and_save_corpus()
        self.add_tokens_and_save_tokenizer()
        self.load_and_resize_model()
        self.train_model()
