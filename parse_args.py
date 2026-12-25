from ast import parse
import os
import argparse
from models.basemodels_mlp import cusMLP
import torch
import models
from utils import basics
import wandb
import json
import hashlib
import time
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_random_seeds(value):

    value = value.strip().strip("[]")

    try:
        seeds = [int(seed.strip()) for seed in value.split(",") if seed.strip()]
    
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Random seeds must be integers, for example: --rs \"[0, 1, 2]\""
        )

    if not seeds:
        raise argparse.ArgumentTypeError(
            "No random seeds provided. Default random seeds will be used."
        )

    return seeds


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def collect_args():
    parser = argparse.ArgumentParser()
    
    # experiments
    parser.add_argument('--experiment',
                        type=str,
                        choices=[
                            'baseline',
                            'CFair',
                            'LAFTR',
                            'LNL',
                            'EnD',
                            'DomainInd',
                            'resampling',
                            'ODR',
                            'SWA',
                            'SWAD',
                            'SAM',
                            'GSAM',
                            'SAMSWAD',
                            'GroupDRO',
                            'BayesCNN',
                            'resamplingSWAD',
                            'SAMMOO',
                            'MGDASAM',
                            'SAMFW',
                            'WGSAM'
                        ])

    parser.add_argument('--experiment_name', type=str, default='test')
    parser.add_argument('--wandb_name', type=str, default='baseline')
    parser.add_argument('--if_wandb', type=bool, default=False)
    parser.add_argument('--dataset_name', default='CXP', choices=['CXP', 'HAM10000', 'PAPILA'])
    
    parser.add_argument('--resume_path', type = str, default='', help = 'explicitly indentify checkpoint path to resume.')
    
    parser.add_argument('--sensitive_name', default='Sex', choices=['Sex', 'Age', 'Race', 'skin_type', 'Insurance'])
    parser.add_argument('--is_3d', type=bool, default=False)
    parser.add_argument('--is_tabular', type=bool, default=False)
    
    # training 
    parser.add_argument('--rs', type=parse_random_seeds, default=None, help = 'Random seeds')
    parser.add_argument('--random_seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--no_cuda', dest='cuda', action='store_false')
    parser.add_argument('--lr', type=float, default=1e-4, help = 'learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help = 'weight decay for optimizer')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1, help = 'decay rate of the learning rate')
    parser.add_argument('--lr_decay_period', type=float, default=10, help = 'decay period of the learning rate')
    parser.add_argument('--total_epochs', type=int, default=15, help = 'total training epochs')
    parser.add_argument('--early_stopping', type=int, default=5, help = 'early stopping epochs')
    parser.add_argument('--test_mode', type=bool, default=False, help = 'if using test mode')
    parser.add_argument('--hyper_search', type=bool, default=False, help = 'if searching hyper-parameters')
    
    # testing
    parser.add_argument('--hash_id', type=str, default = '')
    
    # strategy for validation
    parser.add_argument('--val_strategy', type=str, default='loss', choices=['loss', 'worst_auc'], help='strategy for selecting val model')
    
    # cross-domain
    parser.add_argument('--cross_testing', action='store_true')
    parser.add_argument('--source_domain', default='', choices=['CXP', 'MIMIC_CXR', 'ADNI', 'ADNI3T'])
    parser.add_argument('--target_domain', default='', choices=['CXP', 'MIMIC_CXR', 'ADNI', 'ADNI3T'])
    parser.add_argument('--cross_testing_model_path', type=str, default='', help='path of the models of three random seeds')
    parser.add_argument('--cross_testing_model_path_single', type=str, default='', help='path of the models')
    
    # network
    parser.add_argument('--backbone', default = 'cusResNet18', choices=['cusResNet18', 'cusResNet50','cusDenseNet121',
                                                                        'cusResNet18_3d', 'cusResNet50_3d', 'cusMLP'])
    parser.add_argument('--pretrained', type=bool, default=True, help = 'if use pretrained ResNet backbone')
    parser.add_argument('--output_dim', type=int, default=14, help='output dimension of the classification network')
    parser.add_argument('--num_classes', type=int, default=14, help='number of target classes')
    parser.add_argument('--sens_classes', type=int, default=2, help='number of sensitive classes')
    parser.add_argument('--input_channel', type=int, default=3, help='input channel of the images')

    
    parser.add_argument('--resample_which', type=str, default='group', choices=['class', 'balanced'], help='audit step for LAFTR')
    parser.add_argument("--rho", type=float, default=2, help="Rho parameter for SAM.")
    parser.add_argument("--adaptive", type=str2bool, default=False, help="whether using adaptive mode (ASAM) instead of vanilla SAM (Foret et al., 2021).")
    parser.add_argument("--T_max", type=int, default=50, help="Value for LR scheduler")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--fw_max_iter", type=int, default=1)
    parser.add_argument("--fw_max_gamma", type=float, default=0.5)
    parser.add_argument("--recompute_alpha_at_adv", action="store_true")
    parser.add_argument("--beta_reset_every", type=int, default=1, help="Reset the online Frank-Wolfe step counter (and thus gamma_t) every N epochs; 0 disables resetting, matching the literal algorithm's global step counter.")

    
    parser.set_defaults(cuda=torch.cuda.is_available() or torch.backends.mps.is_available())
    
    # logging 
    parser.add_argument('--log_freq', type=int, default=50, help = 'logging frequency (step)')
    
    opt = vars(parser.parse_args())
    opt = create_exerpiment_setting(opt)
    return opt


def create_exerpiment_setting(opt):
    
    # get hash
    
    run_hash = hashlib.sha1()
    run_hash.update(str(time.time()).encode('utf-8'))
    opt['hash'] = run_hash.hexdigest()[:10]
    print('run hash (first 10 digits): ', opt['hash'])
    
    if opt['cuda'] and torch.cuda.is_available():
        opt['device'] = torch.device('cuda')
    elif opt['cuda'] and torch.backends.mps.is_available():
        opt['device'] = torch.device('mps')
    else:
        opt['cuda'] = False
        opt['device'] = torch.device('cpu')

    print("Using device:", opt['device'])
    
    if opt["experiment"] == "SAMMOO":
        if opt["alpha_mode"] == "frank_wolfe":
            experiment_folder = os.path.join(
                "SAMMOO",
                (
                    f"frank_wolfe_"
                    f"iter{opt['fw_max_iter']}_"
                    f"gamma{opt['fw_max_gamma']}"
                ),
            )

        elif opt["alpha_mode"] == "softmax":
            experiment_folder = os.path.join(
                "SAMMOO",
                f"softmax_temp{opt['temperature']}",
            )

        else:
            experiment_folder = os.path.join(
                "SAMMOO",
                opt["alpha_mode"],
            )

    else:
        experiment_folder = opt["experiment"]


    opt["save_folder"] = os.path.join(
        PROJECT_ROOT,
        "model_records",
        opt["dataset_name"],
        opt["sensitive_name"],
        opt["backbone"],
        experiment_folder,
    )



    if not opt['resume_path']:
        opt['resume_path'] = opt['save_folder']
    basics.creat_folder(opt['save_folder'])
    
    optimizer_setting = {
        'optimizer': torch.optim.Adam,
        'lr': opt['lr'],
        'weight_decay': opt['weight_decay'],
    }
    opt['optimizer_setting'] = optimizer_setting
    
    optimizer_setting2 = {
        'optimizer': torch.optim.Adam,
        'lr': opt['lr'],
        'weight_decay': opt['weight_decay'],
    }
    opt['optimizer_setting2'] = optimizer_setting2
    
    opt['dropout'] = 0.5

    # dataset configurations
    if opt['cross_testing']:
        opt['dataset_name'] = opt['target_domain']
    
    with open(os.path.join(PROJECT_ROOT, 'configs/datasets.json'), 'r') as f:
        data_path = json.load(f)

    try:
        data_setting = data_path[opt['dataset_name']]
        data_setting['augment'] = True
        for key, value in data_setting.items():
            if key.endswith('_path') and isinstance(value, str) and value and not os.path.isabs(value):
                data_setting[key] = os.path.join(PROJECT_ROOT, value)
    except:
        data_setting = {}

    opt['data_setting'] = data_setting
    
    # experiment-specific setting
    
    if opt['experiment'] == 'DomainInd':
        opt['output_dim'] *= opt['sens_classes']
    if opt['experiment'] == 'LAFTR' or opt['experiment'] == 'CFair':
        opt['train_sens_classes'] = 2
    else:
        opt['train_sens_classes'] = opt['sens_classes']

    import wandb
    if opt['if_wandb'] == True:
        with open('configs/wandb_init.json') as f:
            wandb_args = json.load(f)
        wandb_args["tags"] = [opt['hash']]
        wandb_args["name"] = opt['experiment']
        wandb.init(**wandb_args, config = opt)
    else:
        wandb = None
        
    return opt, wandb
