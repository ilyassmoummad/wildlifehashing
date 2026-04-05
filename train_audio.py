from audio.model import get_encoder, get_hashcoder
from audio.dataset import get_dataloaders
from audio.train import train_epoch
from general.util import save_checkpoint
from general.optim import setup_optim
from audio.args import args
import os

import warnings
warnings.filterwarnings("ignore", message=".*StreamingMediaDecoder.*")
warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*")


def main(args):

    # --- WandB init ---
    if args.wandb:
        import wandb
        os.makedirs(args.tmpdir, exist_ok=True)
        wandb.init(project=args.projname, entity=args.entity, dir=args.tmpdir)
        wandb.config.update(args)

    # --- Models ---
    encoder, preprocess, dim = get_encoder(args)
    hashcoder_audio = get_hashcoder(dim, args)
    hashcoder_txt = get_hashcoder(dim, args)

    # --- Data ---
    train_loader = get_dataloaders(args, preprocess, train_drop_last=True)[0]

    # --- Optim & Loss ---
    optimizer, scheduler, criterion_inv, criterion_reg, scaler = setup_optim(encoder, hashcoder_audio, hashcoder_txt, train_loader, args)

    # --- Training Loop ---
    for epoch in range(args.epochs):
        train_loss, ssl_loss, reg_loss = train_epoch(encoder, hashcoder_audio, hashcoder_txt, train_loader, optimizer, criterion_inv, criterion_reg, scaler, scheduler, epoch, args)
        print(f"Epoch [{epoch+1}/{args.epochs}], Train Loss: {train_loss:.4f} SSL Loss: {ssl_loss:.4f} TCR Loss: {reg_loss:.4f}")
        epoch_metrics = {"Train Loss": train_loss, "SSL Loss": ssl_loss, "TCR Loss": reg_loss}

        if args.wandb:
            wandb.log(epoch_metrics)

    # --- Save model ---
    save_checkpoint(encoder, hashcoder_audio, hashcoder_txt, args, prefix='biolingual')
    
    # --- WandB finish ---
    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main(args)