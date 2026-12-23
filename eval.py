"""Read-only evaluation of an MST-KDNet student checkpoint."""
import argparse
import torch
from data import make_loader
from models.MSTKDNet import MSTKDNet
from protocol import evaluate, read_config


def load_student(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['model_missing']
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model = MSTKDNet((160, 192, 128), in_channels=4, out_channels=4,
                     init_channels=16, p=0.2, unetr=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/brats.yml')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    cfg, log_dir = read_config(args.config)
    model = load_student(args.checkpoint or log_dir / 'model_best.pth', args.device)
    results = evaluate(model, make_loader(cfg, 'test'), args.device)
    print('modalities,dice_wt,dice_tc,dice_et,hd95_wt,hd95_tc,hd95_et')
    for name, scores in results.items():
        print(name, *(f'{v:.8f}' for v in scores), sep=',')


if __name__ == '__main__':
    main()
