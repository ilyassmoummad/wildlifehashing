import os
import json
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from transformers import ClapProcessor
from torch.nn.utils.rnn import pad_sequence
import torchaudio.transforms as T
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")


class MelSpecPreprocessor:
    """
    CLAP-compatible audio preprocessing for BioLingual, with train/eval behavior.
    - During training: random 10s crop (data augmentation)
    - During eval/inference: center crop or center zero-padding
    """

    def __init__(self, sample_rate=48000, duration=10, n_fft=1024, hop_length=480,
                 f_min=50, f_max=14000, n_mels=64, is_training=False):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_samples = int(sample_rate * duration)
        self.is_training = is_training

        self.melspec = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
        )
        self.power_to_db = T.AmplitudeToDB(top_db=None)
        self._resampler_cache = {}

    def process(self, waveform, sr):
        # Resample if needed
        if sr != self.sample_rate:
            if sr not in self._resampler_cache:
                self._resampler_cache[sr] = T.Resample(sr, self.sample_rate)
            waveform = self._resampler_cache[sr](waveform)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        num_samples = waveform.shape[1]
        if num_samples == self.n_samples:
            pass
        elif num_samples > self.n_samples:
            # Crop
            if self.is_training:
                start = torch.randint(0, num_samples - self.n_samples + 1, (1,)).item()
            else:
                start = max((num_samples - self.n_samples) // 2, 0)
            waveform = waveform[:, start:start + self.n_samples]
        else:
            # Pad
            pad_total = self.n_samples - num_samples
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            waveform = F.pad(waveform, (pad_left, pad_right), value=0.0)

        mel = self.melspec(waveform)
        mel_db = self.power_to_db(mel)
        return mel_db

    def train(self):
        self.is_training = True

    def eval(self):
        self.is_training = False


class INatAudioDataset(Dataset):
    """
    iNat-style audio dataset loader for BioLingual/CLAP-compatible models.
    Automatically filters by supercategory if provided (e.g., 'Aves', 'Amphibia').
    """

    def __init__(self, root, ann_file, processor: ClapProcessor, melprocessor, super_filter=None):
        self.root = root
        self.processor = processor
        self.melprocessor = melprocessor
        self.super_filter = super_filter  # e.g. "Amphibia"

        # Load JSON metadata
        with open(ann_file, "r") as f:
            data = json.load(f)

        self.audio = data["audio"]
        self.annotations = data.get("annotations", [])
        self.categories = data["categories"]

        # Category mappings
        self.catid2name = {cat["id"]: cat["common_name"] for cat in self.categories}
        self.catid2super = {cat["id"]: cat["supercategory"] for cat in self.categories}
        self.audioid2catid = {ann["audio_id"]: ann["category_id"] for ann in self.annotations}

        # Filter by supercategory
        if self.super_filter is not None:
            allowed_catids = {cid for cid, supercat in self.catid2super.items()
                              if supercat.lower() == self.super_filter.lower()}
            self.audio = [a for a in self.audio if self.audioid2catid.get(a["id"], None) in allowed_catids]

        print(f"Loaded {len(self.audio)} audio samples"
              + (f" (filtered for supercategory={self.super_filter})" if self.super_filter else ""))

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, idx):
        audio_info = self.audio[idx]
        audio_path = os.path.join(self.root, audio_info["file_name"])

        # Try loading audio
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            print(f"Skipping corrupted audio: {audio_path} ({e})")
            new_idx = (idx + 1) % len(self.audio)
            return self.__getitem__(new_idx)

        mel_db = self.melprocessor.process(waveform, sr)
        audio_id = audio_info["id"]
        cat_id = self.audioid2catid.get(audio_id, None)
        if cat_id is None:
            new_idx = (idx + 1) % len(self.audio)
            return self.__getitem__(new_idx)

        common_name = self.catid2name[cat_id]
        caption = f"an audio recording of {common_name}"

        inputs = self.processor(
            text=[caption],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        return {
            "input_features": mel_db,
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "is_longer": torch.tensor([0]),
        }, cat_id


def collate_fn(batch):
    inputs, labels = zip(*batch)
    input_ids = pad_sequence([i["input_ids"] for i in inputs], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([i["attention_mask"] for i in inputs], batch_first=True, padding_value=0)
    input_features = torch.stack([i["input_features"] for i in inputs])
    is_longer = torch.stack([i["is_longer"] for i in inputs])

    batch_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_features": input_features,
        "is_longer": is_longer,
    }
    labels = torch.tensor(labels, dtype=torch.long)
    return batch_inputs, labels


def get_dataloaders(args, processor, train_drop_last=True):
    # --- Map CLI names → scientific supercategories ---
    super_map = {
        "amphibians": "Amphibia",
        "aves": "Aves",
        "insects": "Insecta",
        "mammals": "Mammalia",
        "reptiles": "Reptilia",
    }

    super_filter = None
    if getattr(args, "evaldataset", None):
        key = args.evaldataset.replace("inat24-", "").lower()
        super_filter = super_map.get(key, None)
        if super_filter:
            print(f"→ Filtering dataset for supercategory '{super_filter}'")
        else:
            print(f"⚠️ No recognized supercategory for evaldataset={args.evaldataset}, using full dataset.")

    # --- Mel processors ---
    melprocessor_train = MelSpecPreprocessor(
        sample_rate=args.sample_rate, duration=args.audio_duration, is_training=True
    )
    melprocessor_eval = MelSpecPreprocessor(
        sample_rate=args.sample_rate, duration=args.audio_duration, is_training=False
    )

    # --- Datasets ---
    train_dataset = INatAudioDataset(
        root=args.data_dir,
        ann_file=os.path.join(args.data_dir, "train.json"),
        processor=processor,
        melprocessor=melprocessor_train,
    )

    database_dataset = INatAudioDataset(
        root=args.data_dir,
        ann_file=os.path.join(args.data_dir, "val.json"),
        processor=processor,
        melprocessor=melprocessor_eval,
        super_filter=super_filter,
    )

    query_dataset = INatAudioDataset(
        root=args.data_dir,
        ann_file=os.path.join(args.data_dir, "val.json"),
        processor=processor,
        melprocessor=melprocessor_eval,
        super_filter=super_filter,
    )

    # --- DataLoaders ---
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.bs,
        num_workers=args.n_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=train_drop_last,
        collate_fn=collate_fn,
    )

    database_loader = DataLoader(
        database_dataset,
        batch_size=args.bs,
        num_workers=args.n_workers,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    query_loader = DataLoader(
        query_dataset,
        batch_size=args.bs,
        num_workers=args.n_workers,
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    map_k = 1000
    return train_loader, database_loader, query_loader, map_k