import hashlib
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path
from core.logger import log
from core.database import compute_hash


class DataIntegrityManager:
    def __init__(self):
        self.chain = []
        self.root_hash = None
        self.salt = self._generate_salt()
    
    def _generate_salt(self) -> str:
        return hashlib.sha256(str(datetime.now().timestamp()).encode()).hexdigest()[:16]
    
    def create_hash_chain(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df_copy = df.copy()
        df_copy['record_hash'] = None
        df_copy['previous_hash'] = None
        df_copy['chain_index'] = None
        
        previous_hash = '0' * 64
        
        for idx, row in df_copy.iterrows():
            record_data = self._prepare_record_data(row)
            record_hash = self._compute_hash(record_data, previous_hash)
            
            df_copy.loc[idx, 'record_hash'] = record_hash
            df_copy.loc[idx, 'previous_hash'] = previous_hash
            df_copy.loc[idx, 'chain_index'] = idx
            
            previous_hash = record_hash
        
        self.root_hash = previous_hash
        self.chain = df_copy[['chain_index', 'record_hash', 'previous_hash']].to_dict('records')
        
        log.info(f"Created hash chain with {len(df_copy)} records")
        log.info(f"Root hash: {self.root_hash}")
        
        return df_copy
    
    def _prepare_record_data(self, row: pd.Series) -> Dict:
        data = {}
        
        for col, val in row.items():
            if col in ['record_hash', 'previous_hash', 'chain_index']:
                continue
            
            if pd.isna(val):
                data[col] = None
            elif isinstance(val, (datetime, pd.Timestamp)):
                data[col] = val.isoformat()
            else:
                data[col] = str(val)
        
        return data
    
    def _compute_hash(self, data: Dict, previous_hash: str) -> str:
        data_string = json.dumps(data, sort_keys=True)
        combined = data_string + previous_hash + self.salt
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def verify_chain(self, df: pd.DataFrame) -> Tuple[bool, List[Dict]]:
        if 'record_hash' not in df.columns or 'previous_hash' not in df.columns:
            return False, [{'error': 'Hash chain columns not found'}]
        
        violations = []
        previous_hash = '0' * 64
        
        for idx, row in df.iterrows():
            record_data = self._prepare_record_data(row)
            expected_hash = self._compute_hash(record_data, previous_hash)
            actual_hash = row['record_hash']
            
            if expected_hash != actual_hash:
                violations.append({
                    'index': idx,
                    'expected_hash': expected_hash,
                    'actual_hash': actual_hash,
                    'type': 'hash_mismatch'
                })
            
            if row['previous_hash'] != previous_hash:
                violations.append({
                    'index': idx,
                    'expected_previous': previous_hash,
                    'actual_previous': row['previous_hash'],
                    'type': 'chain_break'
                })
            
            previous_hash = actual_hash
        
        if self.root_hash and previous_hash != self.root_hash:
            violations.append({
                'type': 'root_hash_mismatch',
                'expected': self.root_hash,
                'actual': previous_hash
            })
        
        is_valid = len(violations) == 0
        
        if is_valid:
            log.info("Hash chain verification passed")
        else:
            log.warning(f"Hash chain verification failed with {len(violations)} violations")
        
        return is_valid, violations
    
    def detect_tampering(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'record_hash' not in df.columns:
            df = self.create_hash_chain(df)
        
        is_valid, violations = self.verify_chain(df)
        
        df_copy = df.copy()
        df_copy['is_tampered'] = False
        df_copy['tampering_type'] = None
        
        for violation in violations:
            if 'index' in violation:
                df_copy.loc[violation['index'], 'is_tampered'] = True
                df_copy.loc[violation['index'], 'tampering_type'] = violation['type']
        
        return df_copy
    
    def get_integrity_report(self, df: pd.DataFrame) -> Dict:
        is_valid, violations = self.verify_chain(df)
        
        tampered_count = df['is_tampered'].sum() if 'is_tampered' in df.columns else 0
        total_records = len(df)
        
        tampering_types = {}
        for violation in violations:
            v_type = violation.get('type', 'unknown')
            tampering_types[v_type] = tampering_types.get(v_type, 0) + 1
        
        return {
            'is_valid': is_valid,
            'total_records': total_records,
            'tampered_records': int(tampered_count),
            'tampering_percentage': (tampered_count / total_records * 100) if total_records > 0 else 0,
            'root_hash': self.root_hash,
            'violations': violations,
            'tampering_types': tampering_types
        }
    
    def save_chain(self, file_path: Path):
        chain_data = {
            'root_hash': self.root_hash,
            'salt': self.salt,
            'chain': self.chain,
            'timestamp': datetime.now().isoformat()
        }
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w') as f:
            json.dump(chain_data, f, indent=2)
        
        log.info(f"Hash chain saved to {file_path}")
    
    def load_chain(self, file_path: Path):
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Chain file not found: {file_path}")
        
        with open(file_path, 'r') as f:
            chain_data = json.load(f)
        
        self.root_hash = chain_data['root_hash']
        self.salt = chain_data['salt']
        self.chain = chain_data['chain']
        
        log.info(f"Hash chain loaded from {file_path}")


class DigitalSignature:
    def __init__(self):
        pass
    
    def sign_data(self, data: Dict, private_key: Optional[str] = None) -> str:
        if private_key is None:
            private_key = self._generate_mock_key()
        
        data_string = json.dumps(data, sort_keys=True)
        signature = hashlib.sha512((data_string + private_key).encode()).hexdigest()
        
        return signature
    
    def verify_signature(self, data: Dict, signature: str, public_key: Optional[str] = None) -> bool:
        if public_key is None:
            public_key = self._generate_mock_key()
        
        data_string = json.dumps(data, sort_keys=True)
        expected_signature = hashlib.sha512((data_string + public_key).encode()).hexdigest()
        
        return signature == expected_signature
    
    def _generate_mock_key(self) -> str:
        return hashlib.sha256(str(datetime.now().timestamp()).encode()).hexdigest()


class AuditLogger:
    def __init__(self, log_file: Path):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
    
    def log_access(self, user: str, action: str, resource: str, metadata: Optional[Dict] = None):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'user': user,
            'action': action,
            'resource': resource,
            'metadata': metadata or {}
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    
    def log_modification(self, user: str, record_id: str, changes: Dict):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'user': user,
            'action': 'modification',
            'record_id': record_id,
            'changes': changes
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    
    def log_export(self, user: str, data_type: str, record_count: int, destination: str):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'user': user,
            'action': 'export',
            'data_type': data_type,
            'record_count': record_count,
            'destination': destination
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')
    
    def get_audit_trail(self, start_date: Optional[datetime] = None, 
                       end_date: Optional[datetime] = None) -> List[Dict]:
        entries = []
        
        if not self.log_file.exists():
            return entries
        
        with open(self.log_file, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                entry_time = datetime.fromisoformat(entry['timestamp'])
                
                if start_date and entry_time < start_date:
                    continue
                if end_date and entry_time > end_date:
                    continue
                
                entries.append(entry)
        
        return entries
    
    def generate_audit_report(self, start_date: Optional[datetime] = None,
                            end_date: Optional[datetime] = None) -> Dict:
        entries = self.get_audit_trail(start_date, end_date)
        
        action_counts = {}
        user_counts = {}
        
        for entry in entries:
            action = entry['action']
            user = entry['user']
            
            action_counts[action] = action_counts.get(action, 0) + 1
            user_counts[user] = user_counts.get(user, 0) + 1
        
        return {
            'period_start': start_date.isoformat() if start_date else None,
            'period_end': end_date.isoformat() if end_date else None,
            'total_entries': len(entries),
            'action_distribution': action_counts,
            'user_activity': user_counts,
            'entries': entries
        }


class DataProvenance:
    def __init__(self):
        self.provenance_chain = []
    
    def record_origin(self, data_id: str, source: str, timestamp: datetime, 
                     metadata: Optional[Dict] = None):
        entry = {
            'data_id': data_id,
            'event_type': 'origin',
            'source': source,
            'timestamp': timestamp.isoformat(),
            'metadata': metadata or {}
        }
        
        self.provenance_chain.append(entry)
    
    def record_transformation(self, data_id: str, transformation: str, 
                            timestamp: datetime, parameters: Optional[Dict] = None):
        entry = {
            'data_id': data_id,
            'event_type': 'transformation',
            'transformation': transformation,
            'timestamp': timestamp.isoformat(),
            'parameters': parameters or {}
        }
        
        self.provenance_chain.append(entry)
    
    def record_access(self, data_id: str, user: str, timestamp: datetime, purpose: str):
        entry = {
            'data_id': data_id,
            'event_type': 'access',
            'user': user,
            'timestamp': timestamp.isoformat(),
            'purpose': purpose
        }
        
        self.provenance_chain.append(entry)
    
    def get_provenance(self, data_id: str) -> List[Dict]:
        return [entry for entry in self.provenance_chain if entry['data_id'] == data_id]
    
    def get_lineage(self, data_id: str) -> Dict:
        provenance = self.get_provenance(data_id)
        
        if not provenance:
            return {'data_id': data_id, 'lineage': []}
        
        origin = next((e for e in provenance if e['event_type'] == 'origin'), None)
        transformations = [e for e in provenance if e['event_type'] == 'transformation']
        accesses = [e for e in provenance if e['event_type'] == 'access']
        
        return {
            'data_id': data_id,
            'origin': origin,
            'transformations': transformations,
            'accesses': accesses,
            'total_events': len(provenance)
        }
    
    def verify_provenance(self, data_id: str) -> bool:
        provenance = self.get_provenance(data_id)
        
        if not provenance:
            return False
        
        has_origin = any(e['event_type'] == 'origin' for e in provenance)
        
        if not has_origin:
            return False
        
        timestamps = [datetime.fromisoformat(e['timestamp']) for e in provenance]
        is_chronological = all(timestamps[i] <= timestamps[i+1] for i in range(len(timestamps)-1))
        
        return is_chronological
