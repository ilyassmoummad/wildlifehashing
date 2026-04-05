from image.model import get_encoder, get_hashcoder
from image.eval import run_evaluation
from image.args import args
import torch
import os


def main(args):

    # --- Models ---
    encoder, _, preprocess_eval, tokenizer, dim = get_encoder(args)
    bioclip, _, _, _, _ = get_encoder(args)
    hashcoder_img = get_hashcoder(dim, args)
    hashcoder_txt = get_hashcoder(dim, args)

    # --- Load Checkpoint ---
    if args.ckpt:
        if os.path.isfile(args.ckpt):
            print(f"Loading checkpoint from {args.ckpt}")
            checkpoint = torch.load(args.ckpt, map_location=args.device)
            encoder.load_state_dict(checkpoint['encoder'])
            hashcoder_img.load_state_dict(checkpoint['hashcoder_img'])
            hashcoder_txt.load_state_dict(checkpoint['hashcoder_txt'])
        else:
            raise FileNotFoundError(f"No checkpoint found at {args.ckpt}")

    # --- Eval ---
    if args.evaldataset in ['inat21-amphibians', 'inat21-animalia', 'inat21-arachnids', 'inat21-birds', 'inat21-fungi', 'inat21-insects', 'inat21-mammals', 'inat21-mollusks', 'inat21-plants', 'inat21-rayfish', 'inat21-reptiles']: #inat21 supercategories
        from image.inat21 import get_dataloaders
        _, database_loader, query_loader, map_k = get_dataloaders(args, preprocess_eval)
        metrics = run_evaluation(bioclip, encoder, hashcoder_img, hashcoder_txt, database_loader, query_loader, tokenizer, map_k, args.device)
    elif args.evaldataset in ['inat24-amphibians', 'inat24-animalia', 'inat24-arachnids', 'inat24-birds', 'inat24-fungi', 'inat24-insects', 'inat24-mammals', 'inat24-mollusks', 'inat24-plants', 'inat24-rayfish', 'inat24-reptiles']: #inat24 supercategories
        from image.inat24 import get_dataloaders
        _, database_loader, query_loader, map_k = get_dataloaders(args, preprocess_eval)
        metrics = run_evaluation(bioclip, encoder, hashcoder_img, hashcoder_txt, database_loader, query_loader, tokenizer, map_k, args.device)


if __name__ == "__main__":
    main(args)