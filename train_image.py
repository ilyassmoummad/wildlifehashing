from image.model import get_encoder, get_hashcoder
from image.dataset import get_dataloaders
from image.train import train_epoch
from general.util import save_checkpoint
from general.optim import setup_optim
from image.args import args
import os


def main(args):

    # --- WandB init ---
    if args.wandb:
        import wandb
        os.makedirs(args.tmpdir, exist_ok=True)
        wandb.init(project=args.projname, entity=args.entity, dir=args.tmpdir)
        wandb.config.update(args)

    # --- Models ---
    encoder, preprocess_train, preprocess_eval, tokenizer, dim = get_encoder(args)
    hashcoder_img = get_hashcoder(dim, args)
    hashcoder_txt = get_hashcoder(dim, args)

    # --- Data ---
    train_loader, database_loader, query_loader, map_k = get_dataloaders(args, preprocess_train, preprocess_eval, train_drop_last=True)

    # --- Optim & Loss ---
    optimizer, scheduler, criterion_inv, criterion_reg, scaler = setup_optim(encoder, hashcoder_img, hashcoder_txt, train_loader, args)

    # --- Training Loop ---
    for epoch in range(args.epochs):
        train_loss, ssl_loss, reg_loss = train_epoch(encoder, hashcoder_img, hashcoder_txt, train_loader, tokenizer, optimizer, criterion_inv, criterion_reg, scaler, scheduler, epoch, args)
        print(f"Epoch [{epoch+1}/{args.epochs}], Train Loss: {train_loss:.4f} SSL Loss: {ssl_loss:.4f} TCR Loss: {reg_loss:.4f}")
        epoch_metrics = {"Train Loss": train_loss, "SSL Loss": ssl_loss, "TCR Loss": reg_loss}

        if args.wandb:
            wandb.log(epoch_metrics)

    # --- Save model ---
    save_checkpoint(encoder, hashcoder_img, hashcoder_txt, args, prefix='bioclip2')
    
    # --- WandB finish ---
    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main(args)