from audio.model import get_encoder, get_hashcoder
from audio.dataset import get_dataloaders
from audio.eval import run_evaluation
from audio.args import args
import torch
import warnings
import os

warnings.filterwarnings("ignore", message=".*StreamingMediaDecoder.*")
warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*")


def main(args):

    # --- Models ---
    encoder, preprocess, dim = get_encoder(args)
    biolingual, _, _ = get_encoder(args)
    hashcoder_audio = get_hashcoder(dim, args)
    hashcoder_txt = get_hashcoder(dim, args)

    # --- Load Checkpoint ---
    if args.ckpt:
        if os.path.isfile(args.ckpt):
            print(f"Loading checkpoint from {args.ckpt}")
            checkpoint = torch.load(args.ckpt, map_location=args.device)
            encoder.load_state_dict(checkpoint['encoder'])
            hashcoder_audio.load_state_dict(checkpoint['hashcoder_img'])
            hashcoder_txt.load_state_dict(checkpoint['hashcoder_txt'])
        else:
            raise FileNotFoundError(f"No checkpoint found at {args.ckpt}")

    # --- Eval ---
    if args.evaldataset in ['inat24-amphibians', 'inat24-aves', 'inat24-insects', 'inat24-mammals', 'inat24-reptiles']: #inat24 subsets
        _, database_loader, query_loader, map_k = get_dataloaders(args, preprocess, train_drop_last=True)
        metrics = run_evaluation(biolingual, encoder, hashcoder_audio, hashcoder_txt, database_loader, query_loader, topk=map_k, device='cuda')


if __name__ == "__main__":
    main(args)