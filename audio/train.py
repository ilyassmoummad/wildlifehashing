import torch
from tqdm import tqdm


def get_features(encoder, input_features, input_ids, attention_mask, freeze_encoder=False):
    """
    Extract audio and text features using BioLingual (CLAP).
    """

    input_features = input_features.swapaxes(-1, -2)  # Audio features: [B, 1, T, n_mels] (required by CLAP encoder)

    if freeze_encoder:
        with torch.no_grad():
            audio_feats = encoder.get_audio_features(input_features)
            txt_feats = encoder.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
    else:
        audio_feats = encoder.get_audio_features(input_features)
        txt_feats = encoder.get_text_features(input_ids=input_ids, attention_mask=attention_mask)

    return audio_feats, txt_feats


def train_epoch(encoder, hashcoder_audio, hashcoder_txt, train_loader, optimizer, criterion_inv, criterion_reg, scaler, scheduler, epoch, args):
    """
    Train one epoch with cross-modal audio ↔ text learning.
    Assumes train_loader yields (batch_inputs, labels) where:
        batch_inputs: dict with keys ["input_features", "input_ids", "attention_mask"]
        labels: tensor of class ids
    """
    freeze_encoder = epoch < args.frozenepochs

    encoder.eval() if freeze_encoder else encoder.train()
    hashcoder_audio.train()
    hashcoder_txt.train()

    total_loss, total_inv, total_reg = 0.0, 0.0, 0.0
    n_batches = 0

    for idx, (batch_inputs, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
        # Move data to device
        labels = labels.to(args.device)
        input_features = batch_inputs["input_features"].to(args.device)
        input_ids = batch_inputs["input_ids"].to(args.device)
        attention_mask = batch_inputs["attention_mask"].to(args.device)

        # Update learning rate scheduler
        it = len(train_loader) * epoch + idx
        for g in optimizer.param_groups:
            g["lr"] = scheduler["lr"][it]

        optimizer.zero_grad()

        with torch.autocast(device_type=args.device, dtype=torch.float16):
            # --- Encode features ---
            audio_feats, txt_feats = get_features(encoder, input_features, input_ids, attention_mask, freeze_encoder)

            # --- Project into hash space ---
            audio_proj = hashcoder_audio(audio_feats)
            txt_proj = hashcoder_txt(txt_feats)

            audio_codes = (audio_proj > 0).to(audio_proj.dtype)
            txt_codes = (txt_proj > 0).to(txt_proj.dtype)

            # --- Cross-modal loss (symmetrized) ---
            loss_inv = 0.5 * (criterion_inv(audio_proj, txt_codes) + criterion_inv(txt_proj, audio_codes))

            # --- Regularization loss ---
            loss_reg = 0.5 * (criterion_reg(audio_proj) + criterion_reg(txt_proj))

            # --- Total loss ---
            loss = args.coeff_inv * loss_inv + args.coeff_reg * loss_reg

        # --- Backward + optimizer step ---
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # --- Logging accumulators ---
        total_loss += loss.item()
        total_inv += loss_inv.item()
        total_reg += loss_reg.item()
        n_batches += 1

    # Compute averages
    avg_loss = total_loss / n_batches
    avg_inv = total_inv / n_batches
    avg_reg = total_reg / n_batches

    return avg_loss, avg_inv, avg_reg