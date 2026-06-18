import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import joblib
from core.logger import log
from config.settings import settings


class FlightDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: Optional[np.ndarray] = None):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.FloatTensor(labels) if labels is not None else None
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx]


class LSTMDetector(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2):
        super(LSTMDetector, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)
        
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        
        self.batch_norm1 = nn.BatchNorm1d(hidden_size)
        self.batch_norm2 = nn.BatchNorm1d(64)
    
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        lstm_out = lstm_out.permute(1, 0, 2)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = attn_out.permute(1, 0, 2)
        
        out = attn_out[:, -1, :]
        
        out = self.batch_norm1(out)
        out = self.dropout(out)
        out = self.relu(out)
        
        out = self.fc1(out)
        out = self.batch_norm2(out)
        out = self.dropout(out)
        out = self.relu(out)
        
        out = self.fc2(out)
        out = self.dropout(out)
        out = self.relu(out)
        
        out = self.fc3(out)
        out = self.sigmoid(out)
        
        return out


class SpoofingDetector:
    def __init__(self):
        self.isolation_forest = None
        self.lstm_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.contamination = settings.ISOLATION_FOREST_CONTAMINATION
        self.sequence_length = settings.LSTM_SEQUENCE_LENGTH
        self.hidden_size = settings.LSTM_HIDDEN_SIZE
        self.num_layers = settings.LSTM_NUM_LAYERS
        self.dropout = settings.LSTM_DROPOUT
    
    def train_isolation_forest(self, X: np.ndarray, feature_names: List[str]) -> Dict:
        log.info("Training Isolation Forest model")
        
        self.feature_names = feature_names
        X_scaled = self.scaler.fit_transform(X)
        
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=200,
            max_samples='auto'
        )
        
        self.isolation_forest.fit(X_scaled)
        
        scores = self.isolation_forest.decision_function(X_scaled)
        predictions = self.isolation_forest.predict(X_scaled)
        
        metrics = {
            'model_type': 'IsolationForest',
            'n_estimators': 200,
            'contamination': self.contamination,
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'anomaly_ratio': np.sum(predictions == -1) / len(predictions)
        }
        
        log.info(f"Isolation Forest trained. Anomaly ratio: {metrics['anomaly_ratio']:.2%}")
        
        return metrics
    
    def train_lstm(self, sequences: np.ndarray, labels: np.ndarray, 
                   input_size: int, epochs: int = 50, batch_size: int = 32) -> Dict:
        log.info("Training LSTM model")
        
        X_train, X_val, y_train, y_val = train_test_split(
            sequences, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_dataset = FlightDataset(X_train, y_train)
        val_dataset = FlightDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        self.lstm_model = LSTMDetector(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)
        
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.lstm_model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            self.lstm_model.train()
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.lstm_model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.lstm_model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            self.lstm_model.eval()
            val_loss = 0
            val_preds = []
            val_true = []
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.lstm_model(batch_X).squeeze()
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    val_preds.extend(outputs.cpu().numpy())
                    val_true.extend(batch_y.cpu().numpy())
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                log.info(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if patience_counter >= max_patience:
                log.info(f"Early stopping at epoch {epoch+1}")
                break
        
        val_preds = np.array(val_preds)
        val_true = np.array(val_true)
        val_pred_labels = (val_preds > 0.5).astype(int)
        
        auc_score = roc_auc_score(val_true, val_preds)
        
        metrics = {
            'model_type': 'LSTM',
            'input_size': input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss,
            'auc_score': auc_score,
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        
        log.info(f"LSTM trained. AUC Score: {auc_score:.4f}")
        
        return metrics
    
    def predict_isolation_forest(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.isolation_forest is None:
            raise ValueError("Isolation Forest model not trained")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.isolation_forest.predict(X_scaled)
        scores = self.isolation_forest.decision_function(X_scaled)
        
        anomaly_labels = (predictions == -1).astype(int)
        anomaly_scores = -scores
        
        return anomaly_labels, anomaly_scores
    
    def predict_lstm(self, sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.lstm_model is None:
            raise ValueError("LSTM model not trained")
        
        self.lstm_model.eval()
        dataset = FlightDataset(sequences)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        predictions = []
        
        with torch.no_grad():
            for batch_X in loader:
                batch_X = batch_X.to(self.device)
                outputs = self.lstm_model(batch_X).squeeze()
                predictions.extend(outputs.cpu().numpy())
        
        predictions = np.array(predictions)
        labels = (predictions > 0.5).astype(int)
        
        return labels, predictions
    
    def ensemble_predict(self, X: np.ndarray, sequences: np.ndarray) -> Dict:
        iso_labels, iso_scores = self.predict_isolation_forest(X)
        lstm_labels, lstm_scores = self.predict_lstm(sequences)
        
        iso_weights = 0.4
        lstm_weights = 0.6
        
        combined_scores = iso_weights * iso_scores + lstm_weights * lstm_scores
        combined_labels = (combined_scores > 0.5).astype(int)
        
        return {
            'labels': combined_labels,
            'scores': combined_scores,
            'iso_labels': iso_labels,
            'iso_scores': iso_scores,
            'lstm_labels': lstm_labels,
            'lstm_scores': lstm_scores
        }
    
    def save_models(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        if self.isolation_forest is not None:
            joblib.dump(self.isolation_forest, path / 'isolation_forest.pkl')
            joblib.dump(self.scaler, path / 'scaler.pkl')
        
        if self.lstm_model is not None:
            torch.save({
                'model_state_dict': self.lstm_model.state_dict(),
                'input_size': self.lstm_model.lstm.input_size,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout
            }, path / 'lstm_model.pth')
        
        with open(path / 'feature_names.txt', 'w') as f:
            f.write('\n'.join(self.feature_names))
        
        log.info(f"Models saved to {path}")
    
    def load_models(self, path: Path):
        path = Path(path)
        
        if (path / 'isolation_forest.pkl').exists():
            self.isolation_forest = joblib.load(path / 'isolation_forest.pkl')
            self.scaler = joblib.load(path / 'scaler.pkl')
        
        if (path / 'lstm_model.pth').exists():
            checkpoint = torch.load(path / 'lstm_model.pth', map_location=self.device)
            self.lstm_model = LSTMDetector(
                input_size=checkpoint['input_size'],
                hidden_size=checkpoint['hidden_size'],
                num_layers=checkpoint['num_layers'],
                dropout=checkpoint['dropout']
            ).to(self.device)
            self.lstm_model.load_state_dict(checkpoint['model_state_dict'])
            self.lstm_model.eval()
        
        if (path / 'feature_names.txt').exists():
            with open(path / 'feature_names.txt', 'r') as f:
                self.feature_names = f.read().split('\n')
        
        log.info(f"Models loaded from {path}")


class ModelEvaluator:
    def __init__(self):
        pass
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_scores: np.ndarray) -> Dict:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else 0.5
        
        cm = confusion_matrix(y_true, y_pred)
        
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc,
            'true_positives': tp,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'confusion_matrix': cm.tolist()
        }
        
        return metrics
    
    def print_report(self, metrics: Dict):
        print("\n" + "="*50)
        print("MODEL EVALUATION REPORT")
        print("="*50)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1_score']:.4f}")
        print(f"AUC-ROC:   {metrics['auc_roc']:.4f}")
        print("\nConfusion Matrix:")
        print(f"TP: {metrics['true_positives']} | FP: {metrics['false_positives']}")
        print(f"FN: {metrics['false_negatives']} | TN: {metrics['true_negatives']}")
        print("="*50 + "\n")
