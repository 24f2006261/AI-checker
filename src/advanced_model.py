import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# Define a custom dataset class
class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
            truncation=True
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_advanced_model():
    """
    Fine-tunes a pre-trained BERT model for text classification.
    """
    # Load the processed data
    try:
        df = pd.read_csv('data/processed_text_data.csv')
    except FileNotFoundError:
        print("Error: The file 'data/processed_text_data.csv' was not found.")
        print("Please run the text_processing.py script first.")
        return

    # Encode the labels
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label_encoded'], test_size=0.3, random_state=42, stratify=df['label_encoded']
    )

    # Initialize tokenizer and model
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

    # Create datasets and dataloaders
    train_dataset = TextClassificationDataset(X_train.tolist(), y_train.tolist(), tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

    # Set up optimizer and device
    optimizer = AdamW(model.parameters(), lr=5e-5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Training loop
    model.train()
    for epoch in range(3):  # Fine-tune for a few epochs
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}, Loss: {loss.item()}")

    # Ensure the models directory exists
    os.makedirs('models', exist_ok=True)

    # Save the fine-tuned model and tokenizer
    model.save_pretrained('models/advanced_bert_model')
    tokenizer.save_pretrained('models/advanced_bert_model')
    print("Advanced model fine-tuned and saved to models/advanced_bert_model")

if __name__ == "__main__":
    train_advanced_model()
