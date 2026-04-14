__all__ = ['PatchTST_VarToken']

from typing import Dict, Optional

from torch import Tensor
from torch import nn

from layers.PatchTST_VarToken_backbone import PatchTST_VarToken_backbone
from layers.PatchTST_layers import series_decomp


class Model(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = 'BatchNorm',
        attn_dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = 'auto',
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = 'zeros',
        learn_pe: bool = True,
        pretrain_head: bool = False,
        head_type: str = 'flatten',
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__()

        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len

        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout

        individual = configs.individual

        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        var_token_head_type = getattr(configs, 'var_token_head_type', 'channel')
        input_mode = getattr(configs, 'input_mode', 'global_interleave')
        interaction_mode = getattr(configs, 'interaction_mode', 'full')
        prediction_token_usage = getattr(configs, 'prediction_token_usage', 'all_tokens')
        variate_compression_mode = getattr(configs, 'variate_compression_mode', 'none')
        num_latent_tokens = getattr(configs, 'num_latent_tokens', 4)
        latent_diversity_loss = getattr(configs, 'latent_diversity_loss', 'none')
        latent_prediction_usage = getattr(configs, 'latent_prediction_usage', 'encoder_only')
        latent_variance_floor = getattr(configs, 'latent_variance_floor', 0.1)
        slot_num_iterations = getattr(configs, 'slot_num_iterations', 3)
        slot_eps = getattr(configs, 'slot_eps', 1e-8)
        slot_balance_weight = getattr(configs, 'slot_balance_weight', 1e-3)
        perceiver_refinement_layers = getattr(configs, 'perceiver_refinement_layers', 1)
        save_attention_maps = getattr(configs, 'save_attention_maps', False)
        store_attn = store_attn or save_attention_maps

        if input_mode == 'channel_patch_global_variate' and var_token_head_type != 'channel':
            raise ValueError(
                'PatchTST_VarToken input_mode=channel_patch_global_variate only supports var_token_head_type=channel'
            )
        if input_mode == 'channel_patch_global_variate' and interaction_mode != 'full':
            raise ValueError(
                'PatchTST_VarToken input_mode=channel_patch_global_variate only supports interaction_mode=full'
            )
        if var_token_head_type == 'global' and interaction_mode != 'full':
            raise ValueError(
                f'PatchTST_VarToken does not support var_token_head_type=global with interaction_mode={interaction_mode}'
            )
        if var_token_head_type == 'global' and prediction_token_usage != 'all_tokens':
            raise ValueError(
                'PatchTST_VarToken does not support var_token_head_type=global with prediction_token_usage=patch_only'
            )
        if variate_compression_mode != 'none' and input_mode != 'channel_patch_global_variate':
            raise ValueError(
                'PatchTST_VarToken variate compression only supports input_mode=channel_patch_global_variate'
            )
        if variate_compression_mode != 'none' and var_token_head_type != 'channel':
            raise ValueError(
                'PatchTST_VarToken variate compression only supports var_token_head_type=channel'
            )
        if variate_compression_mode != 'none' and interaction_mode != 'full':
            raise ValueError(
                'PatchTST_VarToken variate compression only supports interaction_mode=full'
            )

        self.decomposition = decomposition
        backbone_kwargs = dict(
            c_in=c_in,
            context_window=context_window,
            target_window=target_window,
            patch_len=patch_len,
            stride=stride,
            max_seq_len=max_seq_len,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ff=d_ff,
            norm=norm,
            attn_dropout=attn_dropout,
            dropout=dropout,
            act=act,
            key_padding_mask=key_padding_mask,
            padding_var=padding_var,
            attn_mask=attn_mask,
            res_attention=res_attention,
            pre_norm=pre_norm,
            store_attn=store_attn,
            pe=pe,
            learn_pe=learn_pe,
            fc_dropout=fc_dropout,
            head_dropout=head_dropout,
            padding_patch=padding_patch,
            pretrain_head=pretrain_head,
            head_type=head_type,
            individual=individual,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            verbose=verbose,
            var_token_head_type=var_token_head_type,
            input_mode=input_mode,
            interaction_mode=interaction_mode,
            prediction_token_usage=prediction_token_usage,
            variate_compression_mode=variate_compression_mode,
            num_latent_tokens=num_latent_tokens,
            latent_diversity_loss=latent_diversity_loss,
            latent_prediction_usage=latent_prediction_usage,
            latent_variance_floor=latent_variance_floor,
            slot_num_iterations=slot_num_iterations,
            slot_eps=slot_eps,
            slot_balance_weight=slot_balance_weight,
            perceiver_refinement_layers=perceiver_refinement_layers,
            **kwargs,
        )

        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_VarToken_backbone(**backbone_kwargs)
            self.model_res = PatchTST_VarToken_backbone(**backbone_kwargs)
        else:
            self.model = PatchTST_VarToken_backbone(**backbone_kwargs)

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init = res_init.permute(0, 2, 1)
            trend_init = trend_init.permute(0, 2, 1)
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0, 2, 1)
        else:
            x = x.permute(0, 2, 1)
            x = self.model(x)
            x = x.permute(0, 2, 1)
        return x

    def _combine_auxiliary_losses(self, *loss_dicts: Dict[str, Tensor]) -> Dict[str, Tensor]:
        combined: Dict[str, Tensor] = {}
        for loss_dict in loss_dicts:
            for key, value in loss_dict.items():
                if key in combined:
                    combined[key] = combined[key] + value
                else:
                    combined[key] = value
        return combined

    def get_auxiliary_losses(self) -> Dict[str, Tensor]:
        if self.decomposition:
            return self._combine_auxiliary_losses(
                self.model_res.get_auxiliary_losses(),
                self.model_trend.get_auxiliary_losses(),
            )
        return self.model.get_auxiliary_losses()

    def get_attention_payload(self):
        if self.decomposition:
            return {
                'residual': self.model_res.backbone.get_attention_payload(),
                'trend': self.model_trend.backbone.get_attention_payload(),
            }
        return {
            'main': self.model.backbone.get_attention_payload(),
        }
