import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset

# Re-using the Dataset class from the advanced model script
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

def evaluate_models():
    """
    Loads the trained models and evaluates them on the test set.
    """
    # Load and prepare the data
    try:
        df = pd.read_csv('data/processed_text_data.csv')
    except FileNotFoundError:
        print("Error: The file 'data/processed_text_data.csv' was not found.")
        return

    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])

    # Use the same split as in training
    _, X_test_text, _, y_test = train_test_split(
        df['text'], df['label_encoded'], test_size=0.3, random_state=42, stratify=df['label_encoded']
    )

    # Also get the feature data for the baseline model
    _, X_test_features, _, _ = train_test_split(
        df[['perplexity', 'burstiness']], df['label_encoded'], test_size=0.3, random_state=42, stratify=df['label_encoded']
    )

    # --- Baseline Model Evaluation ---
    print("--- Evaluating Baseline Model ---")
    try:
        baseline_model = joblib.load('models/baseline_logistic_regression.pkl')
        y_pred_baseline = baseline_model.predict(X_test_features)

        # Transform the string predictions to their encoded form to match y_test
        y_pred_baseline_encoded = label_encoder.transform(y_pred_baseline)

        precision_b, recall_b, f1_b, _ = precision_recall_fscore_support(y_test, y_pred_baseline_encoded, average='binary')
        accuracy_b = accuracy_score(y_test, y_pred_baseline_encoded)

        print(f"Accuracy: {accuracy_b:.4f}")
        print(f"Precision: {precision_b:.4f}")
        print(f"Recall: {recall_b:.4f}")
        print(f"F1-score: {f1_b:.4f}")

    except FileNotFoundError:
        print("Baseline model not found. Please run baseline_model.py first.")

    # --- Advanced Model Evaluation ---
    print("\n--- Evaluating Advanced Model ---")
    try:
        tokenizer = BertTokenizer.from_pretrained('models/advanced_bert_model')
        model = BertForSequenceClassification.from_pretrained('models/advanced_bert_model')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        test_dataset = TextClassificationDataset(X_test_text.tolist(), y_test.tolist(), tokenizer)
        test_loader = DataLoader(test_dataset, batch_size=2)

        model.eval()
        y_pred_advanced = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                outputs = model(input_ids, attention_mask=attention_mask)
                _, preds = torch.max(outputs.logits, dim=1)
                y_pred_advanced.extend(preds.cpu().numpy())

        precision_a, recall_a, f1_a, _ = precision_recall_fscore_support(y_test, y_pred_advanced, average='binary')
        accuracy_a = accuracy_score(y_test, y_pred_advanced)

        print(f"Accuracy: {accuracy_a:.4f}")
        print(f"Precision: {precision_a:.4f}")
        print(f"Recall: {recall_a:.4f}")
        print(f"F1-score: {f1_a:.4f}")

    except OSError:
        print("Advanced model not found. Please run advanced_model.py first.")

if __name__ == "__main__":
    evaluate_models()
