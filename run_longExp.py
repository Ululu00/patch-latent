import argparse
import os
import torch
from exp.exp_main import Exp_Main
import random
import numpy as np


def build_var_token_experiment_label(args):
    compression_mode = getattr(args, 'variate_compression_mode', 'none')
    if compression_mode == 'none':
        prediction_label = args.prediction_token_usage
        suffix = ''
    else:
        prediction_label = f"latent_{getattr(args, 'latent_prediction_usage', 'encoder_only')}"
        suffix = (
            f"__{compression_mode}"
            f"-k{getattr(args, 'num_latent_tokens', 4)}"
            f"-loss{getattr(args, 'latent_diversity_loss', 'none')}"
            f"-pred{getattr(args, 'latent_prediction_usage', 'encoder_only')}"
        )
        if compression_mode == 'slot_attention_latent':
            suffix += f"-iter{getattr(args, 'slot_num_iterations', 3)}"
            slot_balance_weight = float(getattr(args, 'slot_balance_weight', 1e-3))
            suffix += f"-bal{slot_balance_weight:g}"
            slot_eps = float(getattr(args, 'slot_eps', 1e-8))
            if slot_eps != 1e-8:
                suffix += f"-eps{slot_eps:g}"
        if compression_mode == 'perceiver_latent':
            suffix += f"-ref{getattr(args, 'perceiver_refinement_layers', 1)}"
    return f"{args.input_mode}__{args.var_token_head_type}-{args.interaction_mode}-{prediction_label}{suffix}"


def build_setting(args, run_idx):
    if args.model == 'PatchTST_VarToken':
        dataset_label = (getattr(args, 'benchmark_dataset_name', '') or args.data).lower()
        experiment_label = build_var_token_experiment_label(args)
        setting = f"{dataset_label}_{experiment_label}_pred_len{args.pred_len}_seed{args.random_seed}_{args.model}"
        if args.itr > 1:
            setting = f"{setting}_run{run_idx}"
        return setting

    return '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.factor,
        args.embed,
        args.distil,
        args.des,
        run_idx,
    )


def build_display_label(args, run_idx):
    if args.model == 'PatchTST_VarToken':
        dataset_label = (getattr(args, 'benchmark_dataset_name', '') or args.data).lower()
        if getattr(args, 'variate_compression_mode', 'none') == 'none':
            experiment_label = f"{args.var_token_head_type}-{args.interaction_mode}-{args.prediction_token_usage}"
        else:
            experiment_label = (
                f"{args.var_token_head_type}-{args.interaction_mode}-latent_{args.latent_prediction_usage}"
                f" / {args.variate_compression_mode}"
                f" / k={args.num_latent_tokens}"
                f" / loss={args.latent_diversity_loss}"
            )
            if args.variate_compression_mode == 'slot_attention_latent':
                experiment_label = (
                    f"{experiment_label}"
                    f" / iter={args.slot_num_iterations}"
                    f" / bal={args.slot_balance_weight:g}"
                )
            if args.variate_compression_mode == 'perceiver_latent':
                experiment_label = f"{experiment_label} / ref={args.perceiver_refinement_layers}"
        label = (
            f"{dataset_label} / {args.input_mode} / {experiment_label} / pred_len {args.pred_len} / "
            f"seed {args.random_seed} / {args.model}"
        )
        if args.itr > 1:
            label = f"{label} / run {run_idx}"
        return label
    return build_setting(args, run_idx)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Autoformer & Transformer family for Time Series Forecasting')

    # random seed
    parser.add_argument('--random_seed', type=int, default=2021, help='random seed')

    # basic config
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Informer, Transformer, DLinear, NLinear, Linear, PatchTST, PatchTST_VarToken]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')


    # DLinear
    #parser.add_argument('--individual', action='store_true', default=False, help='DLinear: a linear layer for each variate(channel) individually')

    # PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--var_token_head_type', type=str, default='channel', choices=['channel', 'global'],
                        help='PatchTST_VarToken head type; channel uses per-variable token blocks, global uses all tokens jointly')
    parser.add_argument('--input_mode', type=str, default='global_interleave',
                        choices=['global_interleave', 'channel_patch_global_variate'],
                        help='PatchTST_VarToken input mode; global_interleave uses one global sequence, channel_patch_global_variate uses own-channel patches plus all-channel variates per target channel')
    parser.add_argument('--interaction_mode', type=str, default='full', choices=['full', 'restricted'],
                        help='PatchTST_VarToken encoder interaction mode; restricted blocks cross-channel attention between channel blocks')
    parser.add_argument('--prediction_token_usage', type=str, default='all_tokens', choices=['all_tokens', 'patch_only'],
                        help='PatchTST_VarToken prediction-token usage; patch_only keeps variate tokens in the encoder but excludes them from the final channel head')
    parser.add_argument('--variate_compression_mode', type=str, default='none',
                        choices=['none', 'concat_mlp_latent', 'shared_trunk_latent', 'slot_attention_latent', 'perceiver_latent'],
                        help='PatchTST_VarToken variate compression mode; none keeps raw variate tokens, latent modes replace them with a fixed latent bank')
    parser.add_argument('--num_latent_tokens', type=int, default=4,
                        help='number of latent tokens K used when variate compression is enabled')
    parser.add_argument('--latent_diversity_loss', type=str, default='none', choices=['none', 'orth', 'orth_var'],
                        help='latent-token diversity regularization mode used during training')
    parser.add_argument('--latent_prediction_usage', type=str, default='encoder_only', choices=['encoder_only', 'all_tokens'],
                        help='how compressed latent tokens are used for prediction; encoder_only excludes them from the final head')
    parser.add_argument('--latent_diversity_weight', type=float, default=1e-3,
                        help='weight applied to latent diversity loss during training')
    parser.add_argument('--latent_variance_floor', type=float, default=0.1,
                        help='variance floor used by orth_var latent diversity regularization')
    parser.add_argument('--slot_num_iterations', type=int, default=3,
                        help='number of slot-attention refinement iterations used by slot_attention_latent compression')
    parser.add_argument('--slot_eps', type=float, default=1e-8,
                        help='epsilon used for slot-attention weighted-mean normalization')
    parser.add_argument('--slot_balance_weight', type=float, default=1e-3,
                        help='weight applied to slot-assignment balance loss during training')
    parser.add_argument('--perceiver_refinement_layers', type=int, default=1,
                        help='number of latent-only perceiver refinement blocks used by perceiver_latent compression')
    parser.add_argument('--save_attention_maps', action='store_true', help='save attention maps during test for models that support it')
    parser.add_argument('--attention_map_batches', type=int, default=1, help='number of test batches to save attention maps for')
    parser.add_argument('--attention_map_samples', type=int, default=1, help='number of samples per saved test batch to export attention maps for')
    parser.add_argument('--benchmark_dataset_name', type=str, default='', help='dataset label used for benchmark reporting and attention-map naming')
    parser.add_argument('--attention_output_root', type=str, default='', help='optional directory for storing saved attention-map artifacts')
    parser.add_argument('--attention_run_name', type=str, default='', help='optional concise run label for saved attention-map artifacts')

    # Formers 
    parser.add_argument('--embed_type', type=int, default=0, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=2, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=100, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
    parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')

    args = parser.parse_args()

    # random seed
    fix_seed = args.random_seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)


    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.dvices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            setting = build_setting(args, ii)
            display_label = build_display_label(args, ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(display_label))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(display_label))
            exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(display_label))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = build_setting(args, ii)
        display_label = build_display_label(args, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(display_label))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
        
