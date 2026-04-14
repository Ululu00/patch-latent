from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST, PatchTST_VarToken
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler 

import json
import os
import time

import warnings
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings('ignore')

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def _build_model(self):
        model_dict = {
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'NLinear': NLinear,
            'Linear': Linear,
            'PatchTST': PatchTST,
            'PatchTST_VarToken': PatchTST_VarToken,
        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _unwrap_model(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _build_var_token_compression_suffix(self):
        compression_mode = getattr(self.args, 'variate_compression_mode', 'none')
        if compression_mode == 'none':
            return ''
        num_latent_tokens = getattr(self.args, 'num_latent_tokens', 4)
        latent_diversity_loss = getattr(self.args, 'latent_diversity_loss', 'none')
        latent_prediction_usage = getattr(self.args, 'latent_prediction_usage', 'encoder_only')
        return (
            f'__{compression_mode}'
            f'-k{num_latent_tokens}'
            f'-loss{latent_diversity_loss}'
            f'-pred{latent_prediction_usage}'
            f'{self._build_slot_attention_suffix()}'
            f'{self._build_perceiver_suffix()}'
        )

    def _build_slot_attention_suffix(self):
        compression_mode = getattr(self.args, 'variate_compression_mode', 'none')
        if compression_mode != 'slot_attention_latent':
            return ''
        slot_num_iterations = getattr(self.args, 'slot_num_iterations', 3)
        slot_balance_weight = float(getattr(self.args, 'slot_balance_weight', 1e-3))
        slot_eps = float(getattr(self.args, 'slot_eps', 1e-8))
        suffix = f'-iter{slot_num_iterations}-bal{slot_balance_weight:g}'
        if slot_eps != 1e-8:
            suffix += f'-eps{slot_eps:g}'
        return suffix

    def _build_perceiver_suffix(self):
        compression_mode = getattr(self.args, 'variate_compression_mode', 'none')
        if compression_mode != 'perceiver_latent':
            return ''
        return f'-ref{getattr(self.args, "perceiver_refinement_layers", 1)}'

    def _build_var_token_prediction_label(self):
        compression_mode = getattr(self.args, 'variate_compression_mode', 'none')
        if compression_mode == 'none':
            return getattr(self.args, 'prediction_token_usage', 'all_tokens')
        return f'latent_{getattr(self.args, "latent_prediction_usage", "encoder_only")}'

    def _build_var_token_experiment_label(self):
        input_mode = getattr(self.args, 'input_mode', 'global_interleave')
        head_type = getattr(self.args, 'var_token_head_type', 'channel')
        interaction_mode = getattr(self.args, 'interaction_mode', 'full')
        prediction_label = self._build_var_token_prediction_label()
        return f'{input_mode}__{head_type}-{interaction_mode}-{prediction_label}{self._build_var_token_compression_suffix()}'

    def _get_auxiliary_losses(self):
        core_model = self._unwrap_model()
        if not hasattr(core_model, 'get_auxiliary_losses'):
            return {}
        return core_model.get_auxiliary_losses()

    def _build_test_results_dir(self, setting):
        if self.args.model == 'PatchTST_VarToken':
            dataset_label = (getattr(self.args, 'benchmark_dataset_name', '') or self.args.data).lower()
            experiment_label = self._build_var_token_experiment_label()
            seed = getattr(self.args, 'random_seed', 'na')
            return os.path.join(
                './test_results',
                experiment_label,
                dataset_label,
                f'pred_len{self.args.pred_len}',
                f'seed{seed}',
            )
        return os.path.join('./test_results', setting)

    def _save_attention_artifacts(self, folder_path, batch_idx):
        if not getattr(self.args, 'save_attention_maps', False):
            return False

        core_model = self._unwrap_model()
        if not hasattr(core_model, 'get_attention_payload'):
            return False

        payload_by_branch = core_model.get_attention_payload()
        if not payload_by_branch:
            return False

        dataset_label = getattr(self.args, 'benchmark_dataset_name', '') or self.args.data
        input_mode = getattr(self.args, 'input_mode', 'global_interleave')
        head_type = getattr(self.args, 'var_token_head_type', 'na')
        interaction_mode = getattr(self.args, 'interaction_mode', 'full')
        prediction_token_usage = getattr(self.args, 'prediction_token_usage', 'all_tokens')
        compression_mode = getattr(self.args, 'variate_compression_mode', 'none')
        num_latent_tokens = getattr(self.args, 'num_latent_tokens', 4)
        latent_diversity_loss = getattr(self.args, 'latent_diversity_loss', 'none')
        latent_prediction_usage = getattr(self.args, 'latent_prediction_usage', 'encoder_only')
        slot_num_iterations = getattr(self.args, 'slot_num_iterations', 3)
        slot_eps = getattr(self.args, 'slot_eps', 1e-8)
        slot_balance_weight = getattr(self.args, 'slot_balance_weight', 1e-3)
        perceiver_refinement_layers = getattr(self.args, 'perceiver_refinement_layers', 1)
        pred_len = getattr(self.args, 'pred_len', 'na')
        seed = getattr(self.args, 'random_seed', 'na')
        experiment_tag = f'{dataset_label}_{self._build_var_token_experiment_label()}_pl{pred_len}_s{seed}'
        attention_run_name = getattr(self.args, 'attention_run_name', '').strip() or experiment_tag
        attention_output_root = getattr(self.args, 'attention_output_root', '').strip()

        if attention_output_root:
            attention_dir = attention_output_root
            experiment_name = os.path.basename(attention_dir.rstrip(os.sep))
        else:
            attention_dir = os.path.join(folder_path, 'attention_maps', attention_run_name)
            experiment_name = os.path.basename(attention_dir.rstrip(os.sep))
        os.makedirs(attention_dir, exist_ok=True)
        saved_any = False

        for branch_name, payload in payload_by_branch.items():
            if payload is None:
                continue

            attention_maps = payload.get('attention_maps')
            if attention_maps is None:
                continue

            metadata_path = os.path.join(attention_dir, f'{attention_run_name}_{branch_name}_tokens.json')
            if not os.path.exists(metadata_path):
                metadata = {
                    'dataset': dataset_label,
                    'data_arg': self.args.data,
                    'model_id': self.args.model_id,
                    'attention_run_name': attention_run_name,
                    'input_mode': input_mode,
                    'head_type': head_type,
                    'interaction_mode': interaction_mode,
                    'prediction_token_usage': prediction_token_usage,
                    'variate_compression_mode': compression_mode,
                    'num_latent_tokens': int(num_latent_tokens),
                    'latent_diversity_loss': latent_diversity_loss,
                    'latent_prediction_usage': latent_prediction_usage,
                    'slot_num_iterations': int(slot_num_iterations),
                    'slot_eps': float(slot_eps),
                    'slot_balance_weight': float(slot_balance_weight),
                    'perceiver_refinement_layers': int(perceiver_refinement_layers),
                    'pred_len': int(pred_len),
                    'random_seed': int(seed),
                    'branch': branch_name,
                    'n_vars': int(payload['n_vars']),
                    'patch_num': int(payload['patch_num']),
                    'num_tokens_per_var': int(payload['num_tokens_per_var']),
                    'token_type_ids': payload['token_type_ids'].tolist(),
                    'variable_ids': payload['variable_ids'].tolist(),
                    'patch_position_ids': payload['patch_position_ids'].tolist(),
                    'patch_position_mask': payload['patch_position_mask'].tolist(),
                    'token_labels': payload['token_labels'],
                    'sequence_mode_note': payload.get('sequence_mode_note', ''),
                }
                if 'target_channel_ids' in payload:
                    metadata['target_channel_ids'] = payload['target_channel_ids'].tolist()
                if 'latent_token_ids' in payload:
                    metadata['latent_token_ids'] = payload['latent_token_ids'].tolist()
                if 'encoder_batch_expansion' in payload:
                    metadata['encoder_batch_expansion'] = payload['encoder_batch_expansion']
                if 'slot_mean_usage' in payload:
                    metadata['slot_mean_usage'] = payload['slot_mean_usage'].tolist()
                if 'slot_mean_norm' in payload:
                    metadata['slot_mean_norm'] = payload['slot_mean_norm']
                if 'slot_mean_norms' in payload:
                    metadata['slot_mean_norms'] = payload['slot_mean_norms'].tolist()
                if 'slot_tensor_shape' in payload:
                    metadata['slot_tensor_shape'] = payload['slot_tensor_shape']
                if 'latent_mean_norm' in payload:
                    metadata['latent_mean_norm'] = payload['latent_mean_norm']
                if 'latent_mean_norms' in payload:
                    metadata['latent_mean_norms'] = payload['latent_mean_norms'].tolist()
                if 'latent_tensor_shape' in payload:
                    metadata['latent_tensor_shape'] = payload['latent_tensor_shape']
                with open(metadata_path, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2)

            max_samples = min(getattr(self.args, 'attention_map_samples', 1), attention_maps.shape[1])
            token_labels = payload['token_labels']
            show_ticks = len(token_labels) <= 60

            for sample_idx in range(max_samples):
                sample_attention = attention_maps[:, sample_idx].numpy()
                file_stem = f'{attention_run_name}_{branch_name}_b{batch_idx:04d}_s{sample_idx:02d}'
                np.savez_compressed(
                    os.path.join(attention_dir, f'{file_stem}_attn.npz'),
                    attention_maps=sample_attention,
                    token_type_ids=payload['token_type_ids'].numpy(),
                    variable_ids=payload['variable_ids'].numpy(),
                    patch_position_ids=payload['patch_position_ids'].numpy(),
                    patch_position_mask=payload['patch_position_mask'].numpy(),
                    latent_token_ids=payload.get('latent_token_ids').numpy() if payload.get('latent_token_ids') is not None else np.array([]),
                )

                last_layer_mean = sample_attention[-1].mean(axis=0)
                fig, ax = plt.subplots(figsize=(10, 8))
                im = ax.imshow(last_layer_mean, aspect='auto', cmap='viridis')
                title_line_1 = f'{dataset_label}/{experiment_name} | {attention_run_name} | branch={branch_name}'
                title_line_2 = f'batch={batch_idx} | sample={sample_idx} | last-layer mean attention'
                target_channel_ids = payload.get('target_channel_ids')
                if target_channel_ids is not None and len(target_channel_ids) > 0:
                    target_channel = int(target_channel_ids[sample_idx % len(target_channel_ids)]) + 1
                    title_line_2 = f'{title_line_2} | target_channel={target_channel}'
                ax.set_title(title_line_1 + '\n' + title_line_2, fontsize=10)
                ax.set_xlabel('Key tokens')
                ax.set_ylabel('Query tokens')
                if show_ticks:
                    tick_positions = np.arange(len(token_labels))
                    ax.set_xticks(tick_positions)
                    ax.set_xticklabels(token_labels, rotation=90, fontsize=6)
                    ax.set_yticks(tick_positions)
                    ax.set_yticklabels(token_labels, fontsize=6)
                else:
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.tight_layout()
                fig.savefig(
                    os.path.join(attention_dir, f'{file_stem}_heatmap.png'),
                    dpi=200,
                )
                plt.close(fig)
                saved_any = True

        return saved_any

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
            
        scheduler = lr_scheduler.OneCycleLR(optimizer = model_optim,
                                            steps_per_epoch = train_steps,
                                            pct_start = self.args.pct_start,
                                            epochs = self.args.train_epochs,
                                            max_lr = self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        forecast_loss = criterion(outputs, batch_y)
                        auxiliary_losses = self._get_auxiliary_losses()
                        latent_diversity = auxiliary_losses.get('latent_diversity_loss')
                        slot_balance_loss = auxiliary_losses.get('slot_balance_loss')
                        loss = forecast_loss
                        if latent_diversity is not None:
                            loss = loss + getattr(self.args, 'latent_diversity_weight', 1e-3) * latent_diversity
                        if slot_balance_loss is not None:
                            loss = loss + getattr(self.args, 'slot_balance_weight', 1e-3) * slot_balance_loss
                        train_loss.append(loss.item())
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                    # print(outputs.shape,batch_y.shape)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    forecast_loss = criterion(outputs, batch_y)
                    auxiliary_losses = self._get_auxiliary_losses()
                    latent_diversity = auxiliary_losses.get('latent_diversity_loss')
                    slot_balance_loss = auxiliary_losses.get('slot_balance_loss')
                    loss = forecast_loss
                    if latent_diversity is not None:
                        loss = loss + getattr(self.args, 'latent_diversity_weight', 1e-3) * latent_diversity
                    if slot_balance_loss is not None:
                        loss = loss + getattr(self.args, 'slot_balance_weight', 1e-3) * slot_balance_loss
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                    
                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = self._build_test_results_dir(setting)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        attention_batches_saved = 0
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                # print(outputs.shape,batch_y.shape)
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs  # outputs.detach().cpu().numpy()  # .squeeze()
                true = batch_y  # batch_y.detach().cpu().numpy()  # .squeeze()

                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())

                if attention_batches_saved < getattr(self.args, 'attention_map_batches', 1):
                    if self._save_attention_artifacts(folder_path, i):
                        attention_batches_saved += 1
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        if self.args.test_flop:
            test_params_flop((batch_x.shape[1],batch_x.shape[2]))
            exit()
        preds = np.array(preds)
        trues = np.array(trues)
        inputx = np.array(inputx)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}, rse:{}'.format(mse, mae, rse))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe,rse, corr]))
        np.save(folder_path + 'pred.npy', preds)
        # np.save(folder_path + 'true.npy', trues)
        # np.save(folder_path + 'x.npy', inputx)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if 'Linear' in self.args.model or 'TST' in self.args.model:
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if 'Linear' in self.args.model or 'TST' in self.args.model:
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()  # .squeeze()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
