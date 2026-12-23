"""Train the full MST-KDNet and select checkpoints on validation subjects only."""
import argparse
import random
import numpy as np
import torch
from data import make_data_loaders_divide
from losses import bce_loss, get_losses_divide
from models import build_MSTKDNet
from models.discriminator import get_style_discriminator
from protocol import evaluate, masked, read_config
from solver import make_optimizer_double


def train_step(config, teacher, student, discriminator, opt, opt_d, losses, epoch, x, y):
    opt.zero_grad()
    opt_d.zero_grad()
    full, sf, cf, uf, af, gf, lf = teacher(x)
    miss, sm, cm, um, am, gm, lm = student(masked(x, random.randrange(15)))
    co = losses['co_loss'](config, full, cf, y, miss, cm, sf, sm, epoch)['loss_Co']
    transfer = (0.2 * losses['unetr_loss'](uf, um)
                + 1e8 * losses['evd_loss'](af, am)
                + losses['slkd_loss'](lf, lm, temp=7))
    style = losses['gsm_loss'](gf, gm)
    discriminator.requires_grad_(False)
    adv = bce_loss(discriminator(sm), 0)
    loss = co + transfer + style + 0.0002 * adv
    loss.backward()
    discriminator.requires_grad_(True)
    disc_loss = bce_loss(discriminator(sf.detach()), 0) + bce_loss(discriminator(sm.detach()), 1)
    disc_loss.backward()
    opt.step()
    opt_d.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/brats.yml')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg, root = read_config(args.config)
    root.mkdir(exist_ok=True, parents=True)
    latest, best = root / 'model_last.pth', root / 'model_best.pth'
    if not args.resume and (latest.exists() or best.exists()):
        raise FileExistsError('Use --resume or a new path_to_log to preserve existing checkpoints')
    loaders = make_data_loaders_divide(cfg)
    teacher, student = (m.to(args.device) for m in build_MSTKDNet(inp_dim1=4, inp_dim2=4))
    disc = get_style_discriminator(num_classes=128).to(args.device)
    opt, scheduler = make_optimizer_double(cfg, teacher, student)
    opt_d = torch.optim.Adam(disc.parameters(), lr=float(cfg['lr']), betas=(0.9, 0.99))
    losses = get_losses_divide(cfg)
    start, best_dice = 0, -1.
    modules = dict(model_full=teacher, model_missing=student, d_style=disc,
                   optimizer=opt, optimizer_d=opt_d, scheduler=scheduler)
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=True)
        for key, module in modules.items():
            module.load_state_dict(state[key])
        start, best_dice = state['epochs'], state['dice']
    for epoch in range(start, int(cfg['epochs'])):
        teacher.train()
        student.train()
        disc.train()
        total = 0.
        for x, y in loaders['train']:
            total += train_step(cfg, teacher, student, disc, opt, opt_d, losses,
                                epoch, x.to(args.device), y.to(args.device))
        scheduler.step()
        print('Epoch', epoch + 1, 'loss', total / len(loaders['train']))
        improve = False
        if (epoch + 1) % 10 == 0 or epoch + 1 == int(cfg['epochs']):
            scores = evaluate(student, loaders['eval'], args.device)
            dice = float(np.mean([values[:3] for values in scores.values()]))
            print('Validation mean Dice across 15 masks and 3 regions', dice)
            if dice > best_dice:
                best_dice, improve = dice, True
        state = {key: module.state_dict() for key, module in modules.items()}
        state.update(epochs=epoch + 1, dice=best_dice)
        if improve:
            torch.save(state, best)
        torch.save(state, latest)


if __name__ == '__main__':
    main()
