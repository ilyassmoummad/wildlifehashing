import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# --- Feature extraction ---
def extract_features(encoder, hashcoder, dataloader, device, mode='audio'):
    feats, logits, labels = [], [], []
    encoder.eval(); hashcoder.eval()
    with torch.no_grad():
        for batch_inputs, lbls in tqdm(dataloader, desc=f"Extracting features"):
            input_features = batch_inputs["input_features"].to(device)
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)

            if mode == 'audio':
                input_features = input_features.swapaxes(-1, -2)
                feat = encoder.get_audio_features(input_features)
            else:
                feat = encoder.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            logit = hashcoder(feat)
            feats.append(feat.cpu())
            logits.append(logit.cpu())
            labels.append(lbls.cpu())
    return torch.cat(feats, 0), torch.cat(logits, 0), torch.cat(labels, 0)


# --- Unique text embeddings ---
def encode_unique_texts_from_loader(encoder, hashcoder, query_loader, device='cuda'):
    encoder.eval(); hashcoder.eval()
    label2feat = {}
    label2logit = {}
    
    with torch.no_grad():
        for batch_inputs, labels in query_loader:
            input_ids = batch_inputs["input_ids"].to(device)
            attention_mask = batch_inputs["attention_mask"].to(device)
            
            feats = encoder.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            logits = hashcoder(feats)
            
            for i, l in enumerate(labels):
                lab = int(l.item())
                if lab not in label2feat:
                    label2feat[lab] = feats[i].cpu()
                    label2logit[lab] = logits[i].cpu()
    
    labels_sorted = sorted(label2feat.keys())
    feats_tensor = torch.stack([label2feat[l] for l in labels_sorted])
    logits_tensor = torch.stack([label2logit[l] for l in labels_sorted])
    labels_tensor = torch.tensor(labels_sorted, dtype=torch.long)
    return feats_tensor, logits_tensor, labels_tensor


# --- Batched retrieval ---
def batched_retrieval(q, db, topk=1000, device='cuda', metric='cosine', batch_q=256, batch_db=1024):
    q = q.to(device)
    db = db.to('cpu')
    db_dataset = TensorDataset(db)
    db_loader = DataLoader(db_dataset, batch_size=batch_db, shuffle=False, pin_memory=True)

    if metric == 'cosine':
        q = F.normalize(q, dim=-1)
        db = F.normalize(db, dim=-1).cpu()
        db_dataset = TensorDataset(db)
        db_loader = DataLoader(db_dataset, batch_size=batch_db, shuffle=False, pin_memory=True)

    topk_list = []
    with torch.no_grad():
        for q_start in range(0, q.size(0), batch_q):
            q_batch = q[q_start:q_start+batch_q]
            dist_chunks = []

            for (db_batch,) in db_loader:
                db_batch = db_batch.to(device, non_blocking=True)

                if metric == 'cosine':
                    dist = torch.mm(q_batch, db_batch.t())
                elif metric == 'asymhamming':
                    q_sig = torch.sigmoid(q_batch)
                    dist = -torch.cdist(q_sig, db_batch, p=1)
                else:
                    raise ValueError(f"Unknown metric {metric}")

                dist_chunks.append(dist)

            dist_full = torch.cat(dist_chunks, dim=1)
            k = min(topk, dist_full.size(1))
            topk_idx = dist_full.topk(k, dim=1).indices.cpu()
            topk_list.append(topk_idx)

    return torch.cat(topk_list, dim=0)


# --- mAP computation ---
def compute_map_at_k(retr_idx, db_labels, q_labels, k):
    device = retr_idx.device
    db_labels = db_labels.to(device)
    q_labels = q_labels.to(device)

    retrieved = db_labels[retr_idx[:, :k]]
    relevant = (retrieved == q_labels.unsqueeze(1))
    cumsum_rel = relevant.cumsum(1).float()
    denom = torch.arange(1, k+1, device=device).float()
    precision = cumsum_rel / denom
    AP = (precision * relevant.float()).sum(1) / (relevant.sum(1).clamp(min=1))
    return (100.0 * AP.mean()).item()


def evaluate_t2a_continuous(biolingual, db_loader, query_loader, topk=1000, device='cuda'):
    db_feats, _, db_labels = extract_features(biolingual, nn.Identity(), db_loader, device, mode='audio')
    q_feats, _, q_labels = encode_unique_texts_from_loader(biolingual, nn.Identity(), query_loader, device=device)

    metrics = {}

    topk_idx = batched_retrieval(q_feats, db_feats, topk=topk, device=device, metric='cosine')
    actual_topk = topk_idx.size(1)
    map_val = compute_map_at_k(topk_idx, db_labels, q_labels, actual_topk)
    metrics[f"mAP@{topk}_cosine"] = map_val

    return metrics


def evaluate_t2a_binary(encoder, hashcoder_audio, hashcoder_text, db_loader, query_loader, topk=1000, device='cuda'):
    db_feats, db_logits, db_labels = extract_features(encoder, hashcoder_audio, db_loader, device, mode='audio')
    q_feats, q_logits, q_labels = encode_unique_texts_from_loader(encoder, hashcoder_text, query_loader, device=device)
    db_codes, q_codes = (db_logits > 0).float(), (q_logits > 0).float()

    metrics = {}

    topk_idx = batched_retrieval(q_logits, db_codes, topk=topk, device=device, metric='asymhamming')
    actual_topk = topk_idx.size(1)
    map_val = compute_map_at_k(topk_idx, db_labels, q_labels, actual_topk)
    metrics[f"mAP@{topk}_asymhamming"] = map_val

    return metrics


def run_evaluation(biolingual, encoder, hashcoder_audio, hashcoder_text, db_loader, query_loader, topk=1000, device='cuda'):
    print("BioLingual Retrieval:")
    continuous_metrics = evaluate_t2a_continuous(biolingual, db_loader, query_loader, topk, device)
    print(continuous_metrics)

    print("BioLingual-FT (Hashing) Retrieval:")
    binary_metrics = evaluate_t2a_binary(encoder, hashcoder_audio, hashcoder_text, db_loader, query_loader, topk, device)
    print(binary_metrics)

    metrics = {**continuous_metrics, **binary_metrics}
    return metrics