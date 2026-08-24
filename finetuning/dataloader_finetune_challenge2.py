# dataloader_finetune_challenge2.py

# ======================= EEG Fine-tune Dataset for Challenge 2 ==========================
import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import mne
from typing import List, Optional, Dict, Any
import warnings

warnings.filterwarnings('ignore')


class PsychopathologyDataset(Dataset):
    """
    Dataset for fine-tuning on psychopathology dimensions prediction
    - Creates 2-second windows from EEG data
    - Returns windowed EEG data with corresponding psychopathology scores
    - Specifically targets 'externalizing' dimension
    """

    def __init__(
            self,
            root_dirs: List[str],
            window_length_s: float = 2.0,
            sfreq: int = 100,
            tasks: Optional[List[str]] = None,
            transform=None,
            target_variable: str = 'externalizing',
            min_windows_per_subject: int = 1,
            max_windows_per_subject: int = 1,
            subjects: Optional[List[str]] = None,
            seed: int = 42
    ):
        """
        Args:
            root_dirs: List of root directories containing EEG data
            window_length_s: Window length in seconds (default: 2.0)
            sfreq: Sampling frequency (default: 100 Hz)
            tasks: EEG tasks to include (None = all tasks)
            transform: Data transformations
            target_variable: Psychopathology dimension to predict
            min_windows_per_subject: Minimum windows per subject
            max_windows_per_subject: Maximum windows per subject
            subjects: Restrict to these subject IDs (None = every subject found)
            seed: Seed for per-subject window sampling, so the dataset is reproducible
        """
        self.window_length_s = window_length_s
        self.sfreq = sfreq
        self.window_samples = int(window_length_s * sfreq)  # 200 samples
        self.transform = transform
        self.subjects = set(subjects) if subjects is not None else None
        self._rng = np.random.default_rng(seed)
        self.target_variable = target_variable
        self.min_windows = min_windows_per_subject
        self.max_windows = max_windows_per_subject

        # Default tasks if not specified
        if tasks is None:
            tasks = [
                'contrastChangeDetection', 'seqLearning8target', 'symbolSearch',
                'RestingState', 'surroundSupp', 'DespicableMe',
                'DiaryOfAWimpyKid', 'FunwithFractals', 'ThePresent'
            ]

        self.windows = []
        self.targets = []
        self.subject_ids = []
        self.task_types = []

        print(f"Creating psychopathology dataset for target: {target_variable}")
        print(f"Window: {window_length_s}s ({self.window_samples} samples)")
        print(f"Tasks: {tasks}")

        # First pass: Load all psychopathology scores
        psychopathology_scores = self._load_psychopathology_scores(root_dirs)

        # Second pass: Create EEG windows for subjects with scores
        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                continue

            self._process_directory(root_dir, tasks, psychopathology_scores)

        print(f"Created {len(self.windows)} windows for {len(set(self.subject_ids))} subjects")
        print(f"Target distribution - Mean: {np.mean(self.targets):.3f}, Std: {np.std(self.targets):.3f}")

    def _load_psychopathology_scores(self, root_dirs: List[str]) -> Dict[str, float]:
        """
        Load psychopathology scores from participants.tsv files
        Returns: Dictionary mapping subject_id -> score
        """
        scores = {}

        for root_dir in root_dirs:
            participants_file = os.path.join(root_dir, "participants.tsv")

            if not os.path.exists(participants_file):
                print(f"Warning: participants.tsv not found in {root_dir}")
                continue

            try:
                participants_df = pd.read_csv(participants_file, sep='\t')

                # Check if target variable exists
                if self.target_variable not in participants_df.columns:
                    available_cols = participants_df.columns.tolist()
                    print(f"Warning: {self.target_variable} not found in {participants_file}")
                    print(f"Available columns: {available_cols}")
                    continue

                # Extract scores
                for _, row in participants_df.iterrows():
                    subject_id = row['participant_id']  # Usually 'sub-XXX'
                    score = row[self.target_variable]

                    # Handle missing values
                    if pd.notna(score) and not pd.isnull(score):
                        scores[subject_id] = float(score)

                print(f"Loaded {len(scores)} scores from {participants_file}")

            except Exception as e:
                print(f"Error loading {participants_file}: {e}")

        return scores

    def _process_directory(self, root_dir: str, tasks: List[str], psychopathology_scores: Dict[str, float]):
        """Process a single directory and create EEG windows"""
        subjects = sorted(d for d in os.listdir(root_dir) if d.startswith('sub-'))
        if self.subjects is not None:
            subjects = [d for d in subjects if d in self.subjects]

        for subject in subjects:
            # Check if subject has psychopathology score
            if subject not in psychopathology_scores:
                continue

            subject_score = psychopathology_scores[subject]
            eeg_dir = os.path.join(root_dir, subject, 'eeg')

            if not os.path.isdir(eeg_dir):
                continue

            # Collect all EEG files for this subject
            subject_windows = []

            for task in tasks:
                pattern = f"{subject}_task-{task}*eeg.bdf"
                eeg_files = glob.glob(os.path.join(eeg_dir, pattern))

                for eeg_file in eeg_files:
                    try:
                        windows = self._extract_windows_from_file(eeg_file, task)
                        subject_windows.extend(windows)
                    except Exception as e:
                        print(f"Error processing {eeg_file}: {e}")
                        continue

            # Sample windows for this subject
            if subject_windows:
                n_windows = min(max(self.min_windows, len(subject_windows)), self.max_windows)
                selected_windows = self._rng.choice(
                    len(subject_windows),
                    size=n_windows,
                    replace=False
                )

                for idx in selected_windows:
                    self.windows.append(subject_windows[idx])
                    self.targets.append(subject_score)
                    self.subject_ids.append(subject)
                    self.task_types.append(subject_windows[idx]['task'])

    def _extract_windows_from_file(self, eeg_file: str, task: str) -> List[Dict[str, Any]]:
        """Extract multiple 2-second windows from a single EEG file"""
        windows = []

        try:
            # Load EEG data
            raw = mne.io.read_raw_bdf(eeg_file, preload=True, verbose=False)

            # Ensure correct sampling rate
            if raw.info['sfreq'] != self.sfreq:
                raw.resample(self.sfreq, verbose=False)

            data = raw.get_data()  # (channels, samples)
            total_samples = data.shape[1]

            # Calculate number of possible windows
            n_possible_windows = total_samples // self.window_samples

            if n_possible_windows == 0:
                return windows

            # Extract non-overlapping windows
            for window_idx in range(min(n_possible_windows, 20)):  # Max 20 windows per file
                start_sample = window_idx * self.window_samples
                end_sample = start_sample + self.window_samples

                if end_sample <= total_samples:
                    window_data = data[:, start_sample:end_sample]

                    windows.append({
                        'eeg_data': torch.tensor(window_data, dtype=torch.float32),
                        'task': task,
                        'file': os.path.basename(eeg_file),
                        'window_idx': window_idx,
                        'start_time': start_sample / self.sfreq
                    })

        except Exception as e:
            print(f"Error extracting windows from {eeg_file}: {e}")

        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window_info = self.windows[idx]
        target_score = self.targets[idx]

        eeg_data = window_info['eeg_data']

        if self.transform:
            eeg_data = self.transform(eeg_data)

        return {
            'eeg': eeg_data,  # Shape: (129, 200)
            'target': torch.tensor(target_score, dtype=torch.float32),
            'subject_id': self.subject_ids[idx],
            'task': window_info['task'],
            'file': window_info['file'],
            'window_idx': window_info['window_idx'],
            'start_time': window_info['start_time']
        }

    def get_target_statistics(self):
        """Get statistics about the target variable"""
        targets_array = np.array(self.targets)
        return {
            'mean': np.mean(targets_array),
            'std': np.std(targets_array),
            'min': np.min(targets_array),
            'max': np.max(targets_array),
            'n_subjects': len(set(self.subject_ids))
        }


def psychopathology_collate_fn(batch):
    """Custom collate function for psychopathology dataset"""
    eeg_data = torch.stack([item['eeg'] for item in batch])

    collated_batch = {
        'eeg': eeg_data,
        'targets': {}
    }

    # Handle single target or multiple targets
    if 'target' in batch[0]:
        collated_batch['targets']['single'] = torch.stack([item['target'] for item in batch])
    else:
        for key in batch[0].keys():
            if key not in ['eeg'] and not key.endswith('_subject'):
                collated_batch['targets'][key] = torch.stack([item[key] for item in batch])

    # Add subject information if available
    if 'subject_id' in batch[0]:
        collated_batch['subject_ids'] = [item['subject_id'] for item in batch]

    return collated_batch


'''

base_path = 'D:/EEGChallenge'
root_dirs = [os.path.join(base_path, d) for d in os.listdir(base_path)
             if os.path.isdir(os.path.join(base_path, d)) and d.startswith('R')]

len(root_dirs)
dataset = PsychopathologyDataset(root_dirs=root_dirs, tasks=['contrastChangeDetection'])

len(dataset)
for i in range(20,40):
    # print(dataset[i]['eeg'].shape)
    print(dataset[i]['subject_id'], ": ", dataset[i]['target'])

'''
