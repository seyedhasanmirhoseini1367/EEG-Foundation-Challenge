
# Dataloader for p-factor prediction using raw EEG data
# Randomly samples 2-second windows from random tasks per subject

import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import mne
import warnings
import random

warnings.filterwarnings('ignore')

from typing import List, Tuple, Optional, Dict


class PFactorFineTuneDataset(Dataset):
    """
    Dataset for p-factor prediction using raw EEG data

    Strategy:
    - Each subject has multiple tasks
    - Randomly select one task per subject
    - Extract 2-second windows (200 samples at 100Hz)
    - Return windows with p-factor labels
    """

    def __init__(
            self,
            root_dirs: List[str],
            window_length_s: float = 2.0,
            sfreq: int = 100,
            n_windows_per_subject: int = 10,  # How many windows to extract per subject
            tasks: Optional[List[str]] = None,
            seed: int = 42
    ):
        """
        Args:
            root_dirs: List of data directories (e.g., ['R1_mini_L100_bdf', 'R2_mini_L100_bdf'])
            window_length_s: Window length in seconds (default: 2.0)
            sfreq: Sampling frequency (default: 100 Hz)
            n_windows_per_subject: Number of random windows to extract per subject
            tasks: Tasks to include (None = all tasks)
            seed: Random seed for reproducibility
        """
        self.window_length_s = window_length_s
        self.sfreq = sfreq
        self.window_samples = int(window_length_s * sfreq)  # 200 samples
        self.n_windows_per_subject = n_windows_per_subject

        random.seed(seed)
        np.random.seed(seed)

        # All available tasks
        all_tasks = [
            'contrastChangeDetection', 'seqLearning8target', 'symbolSearch',
            'RestingState', 'surroundSupp', 'DespicableMe',
            'DiaryOfAWimpyKid', 'FunwithFractals', 'ThePresent'
        ]

        self.tasks = tasks if tasks is not None else all_tasks

        # Collect all subjects with p-factor scores
        self.windows = []  # List of (eeg_window, p_factor, subject_id, task)
        self._collect_subjects(root_dirs)

        print(
            f"Created dataset with {len(self.windows)} windows from {len(set([w[2] for w in self.windows]))} subjects")

    def _collect_subjects(self, root_dirs: List[str]):
        """Collect all subjects and extract windows"""
        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                print(f"Warning: {root_dir} does not exist, skipping")
                continue

            # Load participants.tsv for this directory
            participants_file = os.path.join(root_dir, 'participants.tsv')
            if not os.path.exists(participants_file):
                print(f"Warning: {participants_file} not found, skipping {root_dir}")
                continue

            participants_df = pd.read_csv(participants_file, sep='\t')

            # Get all subject folders
            subjects_in_dir = [s for s in os.listdir(root_dir) if s.startswith('sub-')]

            for subject_folder in subjects_in_dir:
                # Extract subject ID (e.g., 'sub-001' -> 'sub-001')
                subject_id = subject_folder

                # Get p-factor score for this subject
                subject_row = participants_df[participants_df['participant_id'] == subject_id]

                if subject_row.empty:
                    continue

                # Check if p_factor column exists
                if 'p_factor' not in subject_row.columns:
                    print(f"Warning: p_factor column not found in {participants_file}")
                    continue

                p_factor = subject_row['p_factor'].values[0]

                # Skip if NaN
                if pd.isna(p_factor):
                    continue

                # Find all EEG files for this subject
                eeg_dir = os.path.join(root_dir, subject_folder, 'eeg')
                if not os.path.exists(eeg_dir):
                    continue

                # Collect task files
                task_files = {}
                for task in self.tasks:
                    pattern = f"{subject_id}_task-{task}*eeg.bdf"
                    files = glob.glob(os.path.join(eeg_dir, pattern))
                    if files:
                        task_files[task] = files[0]  # Take first file if multiple

                if len(task_files) == 0:
                    continue

                # Randomly select one task for this subject
                selected_task = random.choice(list(task_files.keys()))
                selected_file = task_files[selected_task]

                # Extract windows from this file
                windows = self._extract_windows(selected_file, p_factor, subject_id, selected_task)
                self.windows.extend(windows)

    def _extract_windows(
            self,
            eeg_file: str,
            p_factor: float,
            subject_id: str,
            task: str
    ) -> List[Tuple[torch.Tensor, float, str, str]]:
        """
        Extract random 2-second windows from an EEG file

        Returns:
            List of (eeg_window, p_factor, subject_id, task)
        """
        windows = []

        try:
            # Load EEG data
            raw = mne.io.read_raw_bdf(eeg_file, preload=True, verbose=False)

            # Resample if needed
            if raw.info['sfreq'] != self.sfreq:
                raw.resample(self.sfreq, verbose=False)

            data = raw.get_data()  # (n_channels, n_samples)
            n_channels, n_samples = data.shape

            # Check if we have enough data
            if n_samples < self.window_samples:
                return windows

            # Randomly sample n_windows_per_subject windows
            max_start = n_samples - self.window_samples

            # Generate random start indices
            start_indices = np.random.choice(
                max_start,
                size=min(self.n_windows_per_subject, max_start),
                replace=False
            )

            for start_idx in start_indices:
                # Extract window
                window = data[:, start_idx:start_idx + self.window_samples]

                # Check for NaN
                if np.isnan(window).any():
                    continue

                # Convert to tensor
                window_tensor = torch.tensor(window, dtype=torch.float32)

                windows.append((window_tensor, p_factor, subject_id, task))

        except Exception as e:
            print(f"Error loading {eeg_file}: {e}")

        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        """
        Returns:
            eeg: (n_channels, window_samples) tensor - shape (129, 200)
            p_factor: scalar p-factor score
            subject_id: string subject ID
            task: string task name
        """
        window, p_factor, subject_id, task = self.windows[idx]

        return {
            'eeg': window,  # (129, 200)
            'p_factor': torch.tensor(p_factor, dtype=torch.float32),
            'subject_id': subject_id,
            'task': task
        }


def pfactor_raw_collate_fn(batch):
    """Collate function for raw EEG dataset"""
    eeg = torch.stack([item['eeg'] for item in batch])
    p_factor = torch.stack([item['p_factor'] for item in batch])
    subject_ids = [item['subject_id'] for item in batch]
    tasks = [item['task'] for item in batch]

    return {
        'eeg': eeg,  # (batch, 129, 200)
        'p_factor': p_factor,  # (batch,)
        'subject_ids': subject_ids,
        'tasks': tasks
    }


class PFactorRawDatasetAllTasks(Dataset):
    """
    Alternative: Use ALL tasks per subject instead of random selection
    Better for learning but more data/computation
    """

    def __init__(
            self,
            root_dirs: List[str],
            window_length_s: float = 2.0,
            sfreq: int = 100,
            n_windows_per_file: int = 5,
            tasks: Optional[List[str]] = None,
            seed: int = 42
    ):
        self.window_length_s = window_length_s
        self.sfreq = sfreq
        self.window_samples = int(window_length_s * sfreq)
        self.n_windows_per_file = n_windows_per_file

        random.seed(seed)
        np.random.seed(seed)

        all_tasks = [
            'contrastChangeDetection', 'seqLearning8target', 'symbolSearch',
            'RestingState', 'surroundSupp', 'DespicableMe',
            'DiaryOfAWimpyKid', 'FunwithFractals', 'ThePresent'
        ]

        self.tasks = tasks if tasks is not None else all_tasks
        self.windows = []
        self._collect_subjects(root_dirs)

        print(f"Created dataset with {len(self.windows)} windows from ALL tasks")

    def _collect_subjects(self, root_dirs: List[str]):
        """Collect windows from ALL tasks for each subject"""
        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                continue

            participants_file = os.path.join(root_dir, 'participants.tsv')
            if not os.path.exists(participants_file):
                continue

            participants_df = pd.read_csv(participants_file, sep='\t')
            subjects_in_dir = [s for s in os.listdir(root_dir) if s.startswith('sub-')]

            for subject_folder in subjects_in_dir:
                subject_id = subject_folder
                subject_row = participants_df[participants_df['participant_id'] == subject_id]

                if subject_row.empty or 'p_factor' not in subject_row.columns:
                    continue

                p_factor = subject_row['p_factor'].values[0]
                if pd.isna(p_factor):
                    continue

                eeg_dir = os.path.join(root_dir, subject_folder, 'eeg')
                if not os.path.exists(eeg_dir):
                    continue

                # Process ALL tasks
                for task in self.tasks:
                    pattern = f"{subject_id}_task-{task}*eeg.bdf"
                    files = glob.glob(os.path.join(eeg_dir, pattern))

                    for eeg_file in files:
                        windows = self._extract_windows(eeg_file, p_factor, subject_id, task)
                        self.windows.extend(windows)

    def _extract_windows(self, eeg_file, p_factor, subject_id, task):
        """Same as PFactorRawDataset"""
        windows = []

        try:
            raw = mne.io.read_raw_bdf(eeg_file, preload=True, verbose=False)

            if raw.info['sfreq'] != self.sfreq:
                raw.resample(self.sfreq, verbose=False)

            data = raw.get_data()
            n_channels, n_samples = data.shape

            if n_samples < self.window_samples:
                return windows

            max_start = n_samples - self.window_samples
            start_indices = np.random.choice(
                max_start,
                size=min(self.n_windows_per_file, max_start),
                replace=False
            )

            for start_idx in start_indices:
                window = data[:, start_idx:start_idx + self.window_samples]

                if np.isnan(window).any():
                    continue

                window_tensor = torch.tensor(window, dtype=torch.float32)
                windows.append((window_tensor, p_factor, subject_id, task))

        except Exception as e:
            print(f"Error loading {eeg_file}: {e}")

        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window, p_factor, subject_id, task = self.windows[idx]
        return {
            'eeg': window,
            'p_factor': torch.tensor(p_factor, dtype=torch.float32),
            'subject_id': subject_id,
            'task': task
        }


# ===================== Example Usage =====================

if __name__ == '__main__':
    # Example 1: Random task per subject (faster, less data)
    print("=" * 80)
    print("Testing PFactorRawDataset (random task per subject)")
    print("=" * 80)

    dataset = PFactorFineTuneDataset(
        root_dirs=['D:/EEGChallenge/R1_mini_L100_bdf'],
        window_length_s=2.0,
        sfreq=100,
        n_windows_per_subject=10,
        tasks=None  # Use all tasks
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=pfactor_raw_collate_fn,
        num_workers=0
    )

    for batch in dataloader:
        print(f"\nBatch EEG shape: {batch['eeg'].shape}")  # Should be (32, 129, 200)
        print(f"Batch p-factor shape: {batch['p_factor'].shape}")  # Should be (32,)
        print(f"Sample p-factor values: {batch['p_factor'][:5]}")
        print(f"Sample tasks: {batch['tasks'][:5]}")
        print(f"Sample subjects: {batch['subject_ids'][:5]}")
        break

    # Example 2: All tasks per subject (more data, slower)
    print("\n" + "=" * 80)
    print("Testing PFactorRawDatasetAllTasks (all tasks per subject)")
    print("=" * 80)

    dataset_all = PFactorRawDatasetAllTasks(
        root_dirs=['D:/EEGChallenge/R1_mini_L100_bdf'],
        window_length_s=2.0,
        sfreq=100,
        n_windows_per_file=5
    )

    print(f"\nDataset size: {len(dataset_all)}")

    dataloader_all = DataLoader(
        dataset_all,
        batch_size=32,
        shuffle=True,
        collate_fn=pfactor_raw_collate_fn,
        num_workers=0
    )

    for batch in dataloader_all:
        print(f"\nBatch EEG shape: {batch['eeg'].shape}")
        print(f"Sample p-factor values: {batch['p_factor'][:5]}")
        break