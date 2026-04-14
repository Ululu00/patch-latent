__all__ = ['PatchTST_VarToken_backbone']

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from layers.PatchTST_backbone import Flatten_Head, TSTEncoder
from layers.RevIN import RevIN


class SlotAttentionLatentCompressor(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_slots: int,
        num_iterations: int = 3,
        eps: float = 1e-8,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.eps = eps
        self.scale = d_model ** -0.5

        self.input_norm = nn.LayerNorm(d_model)
        self.slot_norm = nn.LayerNorm(d_model)
        self.slot_mlp_norm = nn.LayerNorm(d_model)

        self.project_k = nn.Linear(d_model, d_model)
        self.project_v = nn.Linear(d_model, d_model)
        self.project_q = nn.Linear(d_model, d_model)

        self.slot_mu = nn.Parameter(torch.empty(1, 1, d_model))
        self.slot_log_sigma = nn.Parameter(torch.empty(1, 1, d_model))
        self.slot_id_embedding = nn.Embedding(num_slots, d_model)
        self.gru = nn.GRUCell(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        nn.init.xavier_uniform_(self.slot_mu)
        nn.init.xavier_uniform_(self.slot_log_sigma)

    def forward(self, inputs: Tensor) -> Dict[str, object]:
        bs, _, _ = inputs.shape
        inputs_norm = self.input_norm(inputs)
        keys = self.project_k(inputs_norm)
        values = self.project_v(inputs_norm)

        slot_mu = self.slot_mu.expand(bs, self.num_slots, -1).to(dtype=inputs.dtype)
        slot_sigma = torch.exp(self.slot_log_sigma).expand(bs, self.num_slots, -1).to(dtype=inputs.dtype)
        slot_noise = torch.randn(
            bs,
            self.num_slots,
            self.d_model,
            device=inputs.device,
            dtype=inputs.dtype,
        )
        slots = slot_mu + slot_sigma * slot_noise
        slot_id_emb = self.slot_id_embedding(
            torch.arange(self.num_slots, device=inputs.device)
        ).unsqueeze(0).to(dtype=inputs.dtype)
        slots = slots + slot_id_emb

        final_assignments = None
        for _ in range(self.num_iterations):
            previous_slots = slots
            queries = self.project_q(self.slot_norm(slots)) * self.scale
            attn_logits = torch.einsum('bcd,bkd->bck', keys, queries)
            assignments = torch.softmax(attn_logits, dim=-1)
            assignment_sums = assignments.sum(dim=1)
            updates = torch.einsum('bck,bcd->bkd', assignments, values)
            updates = updates / (assignment_sums.unsqueeze(-1) + self.eps)

            slots = self.gru(
                updates.reshape(bs * self.num_slots, self.d_model),
                previous_slots.reshape(bs * self.num_slots, self.d_model),
            ).reshape(bs, self.num_slots, self.d_model)
            slots = slots + self.mlp(self.slot_mlp_norm(slots))
            final_assignments = assignments

        if final_assignments is None:
            raise RuntimeError('SlotAttentionLatentCompressor requires at least one iteration')

        slot_norms = slots.norm(dim=-1)
        return {
            'slots': slots,
            'slot_assignments': final_assignments,
            'slot_mean_usage': final_assignments.mean(dim=(0, 1)),
            'slot_mean_norm': slot_norms.mean(),
            'slot_mean_norms': slot_norms.mean(dim=0),
            'slot_tensor_shape': list(slots.shape),
        }


class PerceiverLatentRefinementBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.self_attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents: Tensor) -> Tensor:
        attn_input = self.self_attn_norm(latents)
        attn_output, _ = self.self_attn(attn_input, attn_input, attn_input, need_weights=False)
        latents = latents + attn_output
        latents = latents + self.mlp(self.mlp_norm(latents))
        return latents


class PerceiverLatentCompressor(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_latents: int,
        n_heads: int,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        num_refinement_layers: int = 1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_latents = num_latents
        self.num_refinement_layers = num_refinement_layers
        self.scale = d_model ** -0.5

        self.input_norm = nn.LayerNorm(d_model)
        self.latent_query_norm = nn.LayerNorm(d_model)
        self.project_q = nn.Linear(d_model, d_model)
        self.project_k = nn.Linear(d_model, d_model)
        self.project_v = nn.Linear(d_model, d_model)
        self.latent_queries = nn.Parameter(torch.empty(1, num_latents, d_model))
        self.refinement_blocks = nn.ModuleList(
            [
                PerceiverLatentRefinementBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    attn_dropout=attn_dropout,
                    dropout=dropout,
                )
                for _ in range(num_refinement_layers)
            ]
        )

        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)

    def forward(self, inputs: Tensor) -> Dict[str, object]:
        bs, _, _ = inputs.shape
        inputs_norm = self.input_norm(inputs)
        keys = self.project_k(inputs_norm)
        values = self.project_v(inputs_norm)

        latents = self.latent_queries.expand(bs, -1, -1).to(dtype=inputs.dtype)
        queries = self.project_q(self.latent_query_norm(latents)) * self.scale
        cross_attn_logits = torch.matmul(queries, keys.transpose(1, 2))
        cross_attn_weights = torch.softmax(cross_attn_logits, dim=-1)
        cross_attn_output = torch.matmul(cross_attn_weights, values)
        latents = latents + cross_attn_output

        for refinement_block in self.refinement_blocks:
            latents = refinement_block(latents)

        latent_norms = latents.norm(dim=-1)
        return {
            'latents': latents,
            'cross_attention_weights': cross_attn_weights,
            'latent_mean_norm': latent_norms.mean(),
            'latent_mean_norms': latent_norms.mean(dim=0),
            'latent_tensor_shape': list(latents.shape),
        }


class PatchTST_VarToken_backbone(nn.Module):
    def __init__(
        self,
        c_in: int,
        context_window: int,
        target_window: int,
        patch_len: int,
        stride: int,
        max_seq_len: Optional[int] = 1024,
        n_layers: int = 3,
        d_model: int = 128,
        n_heads: int = 16,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        d_ff: int = 256,
        norm: str = 'BatchNorm',
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = 'auto',
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = 'zeros',
        learn_pe: bool = True,
        fc_dropout: float = 0.0,
        head_dropout: float = 0.0,
        padding_patch=None,
        pretrain_head: bool = False,
        head_type: str = 'flatten',
        individual: bool = False,
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        verbose: bool = False,
        var_token_head_type: str = 'channel',
        input_mode: str = 'global_interleave',
        interaction_mode: str = 'full',
        prediction_token_usage: str = 'all_tokens',
        variate_compression_mode: str = 'none',
        num_latent_tokens: int = 4,
        latent_diversity_loss: str = 'none',
        latent_prediction_usage: str = 'encoder_only',
        latent_variance_floor: float = 0.1,
        slot_num_iterations: int = 3,
        slot_eps: float = 1e-8,
        slot_balance_weight: float = 1e-3,
        perceiver_refinement_layers: int = 1,
        **kwargs,
    ):
        super().__init__()

        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch
        patch_num = int((context_window - patch_len) / stride + 1)
        if padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            patch_num += 1

        self.patch_num = patch_num
        self.global_interleave_tokens = patch_num + 1
        self.channel_patch_global_variate_tokens = patch_num + c_in
        self.compressed_channel_tokens = patch_num + num_latent_tokens
        self.num_tokens_per_var = self.global_interleave_tokens
        self.n_vars = c_in
        self.d_model = d_model
        self.pretrain_head = pretrain_head
        self.head_type = head_type
        self.individual = individual
        self.var_token_head_type = var_token_head_type
        self.input_mode = input_mode
        self.interaction_mode = interaction_mode
        self.prediction_token_usage = prediction_token_usage
        self.variate_compression_mode = variate_compression_mode
        self.num_latent_tokens = num_latent_tokens
        self.latent_diversity_loss = latent_diversity_loss
        self.latent_prediction_usage = latent_prediction_usage
        self.slot_num_iterations = slot_num_iterations
        self.slot_eps = slot_eps
        self.slot_balance_weight = slot_balance_weight
        self.perceiver_refinement_layers = perceiver_refinement_layers
        self.is_latent_compression_enabled = variate_compression_mode != 'none'
        self.global_interleave_all_tokens_head_nf = d_model * self.global_interleave_tokens
        self.channel_patch_global_variate_all_tokens_head_nf = d_model * self.channel_patch_global_variate_tokens
        self.compressed_all_tokens_head_nf = d_model * self.compressed_channel_tokens
        self.patch_only_head_nf = d_model * self.patch_num

        if self.pretrain_head:
            raise NotImplementedError('PatchTST_VarToken does not support pretrain_head in this supervised repo')
        if self.head_type != 'flatten':
            raise ValueError(f"Unsupported head_type for PatchTST_VarToken: {self.head_type}")
        if self.var_token_head_type not in {'channel', 'global'}:
            raise ValueError(f"Unknown var_token_head_type: {self.var_token_head_type}")
        if self.input_mode not in {'global_interleave', 'channel_patch_global_variate'}:
            raise ValueError(f"Unknown input_mode: {self.input_mode}")
        if self.interaction_mode not in {'full', 'restricted'}:
            raise ValueError(f"Unknown interaction_mode: {self.interaction_mode}")
        if self.prediction_token_usage not in {'all_tokens', 'patch_only'}:
            raise ValueError(f"Unknown prediction_token_usage: {self.prediction_token_usage}")
        if self.variate_compression_mode not in {'none', 'concat_mlp_latent', 'shared_trunk_latent', 'slot_attention_latent', 'perceiver_latent'}:
            raise ValueError(f"Unknown variate_compression_mode: {self.variate_compression_mode}")
        if self.latent_diversity_loss not in {'none', 'orth', 'orth_var'}:
            raise ValueError(f"Unknown latent_diversity_loss: {self.latent_diversity_loss}")
        if self.latent_prediction_usage not in {'encoder_only', 'all_tokens'}:
            raise ValueError(f"Unknown latent_prediction_usage: {self.latent_prediction_usage}")
        if self.num_latent_tokens <= 0:
            raise ValueError(f'num_latent_tokens must be positive, got {self.num_latent_tokens}')
        if self.slot_num_iterations <= 0:
            raise ValueError(f'slot_num_iterations must be positive, got {self.slot_num_iterations}')
        if self.slot_eps <= 0:
            raise ValueError(f'slot_eps must be positive, got {self.slot_eps}')
        if self.slot_balance_weight < 0:
            raise ValueError(f'slot_balance_weight must be non-negative, got {self.slot_balance_weight}')
        if self.perceiver_refinement_layers < 0:
            raise ValueError(
                f'perceiver_refinement_layers must be non-negative, got {self.perceiver_refinement_layers}'
            )
        if self.var_token_head_type == 'global' and self.individual:
            raise ValueError('PatchTST_VarToken does not support var_token_head_type=global with individual=1')
        if self.var_token_head_type == 'global' and self.interaction_mode != 'full':
            raise ValueError('PatchTST_VarToken does not support var_token_head_type=global with interaction_mode=restricted')
        if self.var_token_head_type == 'global' and self.prediction_token_usage != 'all_tokens':
            raise ValueError('PatchTST_VarToken does not support var_token_head_type=global with prediction_token_usage=patch_only')
        if self.input_mode == 'channel_patch_global_variate' and self.var_token_head_type != 'channel':
            raise ValueError(
                'PatchTST_VarToken channel_patch_global_variate input_mode only supports var_token_head_type=channel'
            )
        if self.input_mode == 'channel_patch_global_variate' and self.interaction_mode != 'full':
            raise ValueError(
                'PatchTST_VarToken channel_patch_global_variate input_mode only supports interaction_mode=full'
            )
        if self.is_latent_compression_enabled and self.input_mode != 'channel_patch_global_variate':
            raise ValueError(
                'PatchTST_VarToken latent variate compression only supports input_mode=channel_patch_global_variate'
            )
        if self.is_latent_compression_enabled and self.var_token_head_type != 'channel':
            raise ValueError(
                'PatchTST_VarToken latent variate compression only supports var_token_head_type=channel'
            )
        if self.is_latent_compression_enabled and self.interaction_mode != 'full':
            raise ValueError(
                'PatchTST_VarToken latent variate compression only supports interaction_mode=full'
            )

        self.backbone = VarTokenEncoder(
            c_in=c_in,
            context_window=context_window,
            patch_num=patch_num,
            patch_len=patch_len,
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
            verbose=verbose,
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

        if self.var_token_head_type == 'channel':
            self.channel_global_interleave_all_tokens_head = Flatten_Head(
                self.individual,
                self.n_vars,
                self.global_interleave_all_tokens_head_nf,
                target_window,
                head_dropout=head_dropout,
            )
            self.channel_patch_global_variate_all_tokens_head = Flatten_Head(
                self.individual,
                self.n_vars,
                self.channel_patch_global_variate_all_tokens_head_nf,
                target_window,
                head_dropout=head_dropout,
            )
            self.channel_compressed_all_tokens_head = Flatten_Head(
                self.individual,
                self.n_vars,
                self.compressed_all_tokens_head_nf,
                target_window,
                head_dropout=head_dropout,
            )
            self.channel_patch_only_head = Flatten_Head(
                self.individual,
                self.n_vars,
                self.patch_only_head_nf,
                target_window,
                head_dropout=head_dropout,
            )
        else:
            self.global_head = GlobalFlattenHead(
                self.n_vars,
                self.global_interleave_tokens,
                d_model,
                target_window,
                head_dropout=head_dropout,
            )

    def _forward_channel_head(self, encoded_tokens: Tensor) -> Tensor:
        if self.is_latent_compression_enabled:
            if self.latent_prediction_usage == 'all_tokens':
                # Compressed all_tokens consumes a shared latent bank; in perceiver_latent these
                # are global summaries rather than the legacy per-channel raw variate tokens.
                head_tokens = encoded_tokens
                expected_tokens = self.compressed_channel_tokens
                expected_nf = self.compressed_all_tokens_head_nf
                head = self.channel_compressed_all_tokens_head
            else:
                head_tokens = encoded_tokens[:, :, :self.patch_num, :]
                expected_tokens = self.patch_num
                expected_nf = self.patch_only_head_nf
                head = self.channel_patch_only_head
        elif self.input_mode == 'global_interleave':
            if self.prediction_token_usage == 'all_tokens':
                head_tokens = encoded_tokens
                expected_tokens = self.global_interleave_tokens
                expected_nf = self.global_interleave_all_tokens_head_nf
                head = self.channel_global_interleave_all_tokens_head
            else:
                head_tokens = encoded_tokens[:, :, 1:, :]
                expected_tokens = self.patch_num
                expected_nf = self.patch_only_head_nf
                head = self.channel_patch_only_head
        else:
            if self.prediction_token_usage == 'all_tokens':
                head_tokens = encoded_tokens
                expected_tokens = self.channel_patch_global_variate_tokens
                expected_nf = self.channel_patch_global_variate_all_tokens_head_nf
                head = self.channel_patch_global_variate_all_tokens_head
            else:
                # patch_only is a prediction-time ablation: keep all variate tokens in the encoder,
                # but use only the own-channel patch outputs in the final channel head.
                head_tokens = encoded_tokens[:, :, :self.patch_num, :]
                expected_tokens = self.patch_num
                expected_nf = self.patch_only_head_nf
                head = self.channel_patch_only_head

        assert head_tokens.shape[2] == expected_tokens, (
            f"Unexpected channel-head token count: got {head_tokens.shape[2]}, expected {expected_tokens}"
        )
        head_input = head_tokens.permute(0, 1, 3, 2)
        assert head_input.shape[2] == self.d_model, (
            f"Unexpected channel-head d_model axis: got {head_input.shape[2]}, expected {self.d_model}"
        )
        assert head_input.shape[3] == expected_tokens, (
            f"Unexpected channel-head token axis: got {head_input.shape[3]}, expected {expected_tokens}"
        )
        actual_nf = head_input.shape[2] * head_input.shape[3]
        assert actual_nf == expected_nf, (
            f"Unexpected channel-head nf: got {actual_nf}, expected {expected_nf}"
        )
        return head(head_input)

    def _forward_global_head(self, encoded_tokens: Tensor) -> Tensor:
        assert self.input_mode == 'global_interleave', (
            f"Global head is only valid for input_mode=global_interleave, got {self.input_mode}"
        )
        head_input = encoded_tokens.permute(0, 1, 3, 2)
        assert head_input.shape[2] == self.d_model, (
            f"Unexpected global-head d_model axis: got {head_input.shape[2]}, expected {self.d_model}"
        )
        assert head_input.shape[3] == self.global_interleave_tokens, (
            f"Unexpected global-head token axis: got {head_input.shape[3]}, expected {self.global_interleave_tokens}"
        )
        return self.global_head(head_input)

    def get_auxiliary_losses(self) -> Dict[str, Tensor]:
        return self.backbone.get_auxiliary_losses()

    def forward(self, z):
        # z: [bs, nvars, seq_len]
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'norm')
            z = z.permute(0, 2, 1)

        context_z = z
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(z)

        patches = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        assert patches.shape[2] == self.patch_num, (
            f"Unexpected patch count: got {patches.shape[2]}, expected {self.patch_num}"
        )

        encoded_tokens = self.backbone(context_z, patches)
        if self.var_token_head_type == 'channel':
            z = self._forward_channel_head(encoded_tokens)
        else:
            z = self._forward_global_head(encoded_tokens)

        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0, 2, 1)
        return z


class GlobalFlattenHead(nn.Module):
    def __init__(self, n_vars: int, num_tokens_per_var: int, d_model: int, target_window: int, head_dropout: float = 0.0):
        super().__init__()
        self.n_vars = n_vars
        self.target_window = target_window
        self.flatten = nn.Flatten(start_dim=1)
        self.linear = nn.Linear(n_vars * num_tokens_per_var * d_model, n_vars * target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        # x: [bs, nvars, d_model, num_tokens_per_var]
        bs = x.shape[0]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x.view(bs, self.n_vars, self.target_window)


class VarTokenEncoder(nn.Module):
    def __init__(
        self,
        c_in: int,
        context_window: int,
        patch_num: int,
        patch_len: int,
        max_seq_len: int = 1024,
        n_layers: int = 3,
        d_model: int = 128,
        n_heads: int = 16,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        d_ff: int = 256,
        norm: str = 'BatchNorm',
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        act: str = "gelu",
        store_attn: bool = False,
        key_padding_mask: bool = 'auto',
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        pe: str = 'zeros',
        learn_pe: bool = True,
        verbose: bool = False,
        input_mode: str = 'global_interleave',
        interaction_mode: str = 'full',
        prediction_token_usage: str = 'all_tokens',
        variate_compression_mode: str = 'none',
        num_latent_tokens: int = 4,
        latent_diversity_loss: str = 'none',
        latent_prediction_usage: str = 'encoder_only',
        latent_variance_floor: float = 0.1,
        slot_num_iterations: int = 3,
        slot_eps: float = 1e-8,
        slot_balance_weight: float = 1e-3,
        perceiver_refinement_layers: int = 1,
        **kwargs,
    ):
        super().__init__()

        self.n_vars = c_in
        self.context_window = context_window
        self.patch_num = patch_num
        self.patch_len = patch_len
        self.d_model = d_model
        self.global_interleave_tokens = patch_num + 1
        self.channel_patch_global_variate_tokens = patch_num + c_in
        self.num_latent_tokens = num_latent_tokens
        self.compressed_channel_tokens = patch_num + num_latent_tokens
        self.num_tokens_per_var = self.global_interleave_tokens
        self.total_tokens = c_in * self.global_interleave_tokens
        self.store_attn = store_attn
        self.input_mode = input_mode
        self.interaction_mode = interaction_mode
        self.prediction_token_usage = prediction_token_usage
        self.variate_compression_mode = variate_compression_mode
        self.latent_diversity_loss = latent_diversity_loss
        self.latent_prediction_usage = latent_prediction_usage
        self.latent_variance_floor = latent_variance_floor
        self.slot_num_iterations = slot_num_iterations
        self.slot_eps = slot_eps
        self.slot_balance_weight = slot_balance_weight
        self.perceiver_refinement_layers = perceiver_refinement_layers
        self.is_latent_compression_enabled = variate_compression_mode != 'none'
        self.base_attn_mask = attn_mask
        self.last_attention_maps: Optional[Tensor] = None
        self.last_token_metadata: Optional[Dict[str, object]] = None
        self.last_auxiliary_losses: Dict[str, Tensor] = {}

        if self.variate_compression_mode not in {'none', 'concat_mlp_latent', 'shared_trunk_latent', 'slot_attention_latent', 'perceiver_latent'}:
            raise ValueError(f"Unknown variate_compression_mode: {self.variate_compression_mode}")
        if self.latent_diversity_loss not in {'none', 'orth', 'orth_var'}:
            raise ValueError(f"Unknown latent_diversity_loss: {self.latent_diversity_loss}")
        if self.latent_prediction_usage not in {'encoder_only', 'all_tokens'}:
            raise ValueError(f"Unknown latent_prediction_usage: {self.latent_prediction_usage}")
        if self.num_latent_tokens <= 0:
            raise ValueError(f'num_latent_tokens must be positive, got {self.num_latent_tokens}')
        if self.slot_num_iterations <= 0:
            raise ValueError(f'slot_num_iterations must be positive, got {self.slot_num_iterations}')
        if self.slot_eps <= 0:
            raise ValueError(f'slot_eps must be positive, got {self.slot_eps}')
        if self.slot_balance_weight < 0:
            raise ValueError(f'slot_balance_weight must be non-negative, got {self.slot_balance_weight}')
        if self.perceiver_refinement_layers < 0:
            raise ValueError(
                f'perceiver_refinement_layers must be non-negative, got {self.perceiver_refinement_layers}'
            )

        self.patch_value_embedding = nn.Linear(patch_len, d_model)
        self.variate_value_embedding = nn.Linear(context_window, d_model)
        self.token_type_embedding = nn.Embedding(2, d_model)
        self.variable_embedding = nn.Embedding(c_in, d_model)
        self.patch_position_embedding = nn.Embedding(patch_num, d_model)
        self.dropout = nn.Dropout(dropout)

        flattened_dim = c_in * d_model
        self.flattened_variate_norm = nn.LayerNorm(flattened_dim)
        self.latent_id_embedding = nn.Embedding(num_latent_tokens, d_model)
        if self.variate_compression_mode == 'concat_mlp_latent':
            self.concat_latent_generators = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(flattened_dim, d_model),
                        nn.GELU(),
                        nn.Linear(d_model, d_model),
                    )
                    for _ in range(num_latent_tokens)
                ]
            )
        else:
            self.concat_latent_generators = None
        if self.variate_compression_mode == 'shared_trunk_latent':
            self.shared_latent_trunk = nn.Sequential(
                nn.Linear(flattened_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.shared_latent_heads = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_latent_tokens)])
        else:
            self.shared_latent_trunk = None
            self.shared_latent_heads = None
        if self.variate_compression_mode == 'slot_attention_latent':
            self.slot_attention_latent = SlotAttentionLatentCompressor(
                d_model=d_model,
                num_slots=num_latent_tokens,
                num_iterations=slot_num_iterations,
                eps=slot_eps,
            )
        else:
            self.slot_attention_latent = None
        if self.variate_compression_mode == 'perceiver_latent':
            self.perceiver_latent = PerceiverLatentCompressor(
                d_model=d_model,
                num_latents=num_latent_tokens,
                n_heads=n_heads,
                attn_dropout=attn_dropout,
                dropout=dropout,
                num_refinement_layers=perceiver_refinement_layers,
            )
        else:
            self.perceiver_latent = None

        encoder_q_len = max(self.total_tokens, self.channel_patch_global_variate_tokens, self.compressed_channel_tokens)
        self.encoder = TSTEncoder(
            encoder_q_len,
            d_model,
            n_heads,
            d_k=d_k,
            d_v=d_v,
            d_ff=d_ff,
            norm=norm,
            attn_dropout=attn_dropout,
            dropout=dropout,
            activation=act,
            res_attention=res_attention,
            n_layers=n_layers,
            pre_norm=pre_norm,
            store_attn=store_attn,
        )

    def _build_global_interleave_metadata(self, n_vars: int, device: torch.device):
        token_type_ids = torch.ones((1, n_vars, self.global_interleave_tokens), dtype=torch.long, device=device)
        token_type_ids[:, :, 0] = 0

        variable_ids = torch.arange(n_vars, device=device, dtype=torch.long).view(1, n_vars, 1)
        variable_ids = variable_ids.expand(1, n_vars, self.global_interleave_tokens)

        patch_position_ids = torch.full((1, n_vars, self.global_interleave_tokens), -1, dtype=torch.long, device=device)
        patch_position_ids[:, :, 1:] = torch.arange(self.patch_num, device=device, dtype=torch.long).view(1, 1, self.patch_num)
        patch_position_mask = patch_position_ids.ge(0)

        return token_type_ids, variable_ids, patch_position_ids, patch_position_mask

    def _build_channel_patch_global_variate_metadata(self, n_vars: int, device: torch.device):
        sequence_length = self.patch_num + n_vars
        token_type_ids = torch.zeros((1, n_vars, sequence_length), dtype=torch.long, device=device)
        token_type_ids[:, :, :self.patch_num] = 1

        target_channel_ids = torch.arange(n_vars, device=device, dtype=torch.long).view(1, n_vars, 1)
        patch_variable_ids = target_channel_ids.expand(1, n_vars, self.patch_num)
        variate_variable_ids = torch.arange(n_vars, device=device, dtype=torch.long).view(1, 1, n_vars).expand(1, n_vars, n_vars)
        variable_ids = torch.cat([patch_variable_ids, variate_variable_ids], dim=2)

        patch_position_ids = torch.full((1, n_vars, sequence_length), -1, dtype=torch.long, device=device)
        patch_position_ids[:, :, :self.patch_num] = torch.arange(self.patch_num, device=device, dtype=torch.long).view(1, 1, self.patch_num)
        patch_position_mask = patch_position_ids.ge(0)

        return token_type_ids, variable_ids, patch_position_ids, patch_position_mask

    def _build_channel_patch_latent_metadata(self, n_vars: int, device: torch.device):
        sequence_length = self.patch_num + self.num_latent_tokens
        token_type_ids = torch.zeros((1, n_vars, sequence_length), dtype=torch.long, device=device)
        token_type_ids[:, :, :self.patch_num] = 1

        target_channel_ids = torch.arange(n_vars, device=device, dtype=torch.long).view(1, n_vars, 1)
        patch_variable_ids = target_channel_ids.expand(1, n_vars, self.patch_num)
        latent_variable_ids = torch.full((1, n_vars, self.num_latent_tokens), -1, dtype=torch.long, device=device)
        variable_ids = torch.cat([patch_variable_ids, latent_variable_ids], dim=2)

        patch_position_ids = torch.full((1, n_vars, sequence_length), -1, dtype=torch.long, device=device)
        patch_position_ids[:, :, :self.patch_num] = torch.arange(self.patch_num, device=device, dtype=torch.long).view(1, 1, self.patch_num)
        patch_position_mask = patch_position_ids.ge(0)

        latent_token_ids = torch.full((1, n_vars, sequence_length), -1, dtype=torch.long, device=device)
        latent_token_ids[:, :, self.patch_num:] = torch.arange(self.num_latent_tokens, device=device, dtype=torch.long).view(1, 1, self.num_latent_tokens)

        return token_type_ids, variable_ids, patch_position_ids, patch_position_mask, latent_token_ids

    def _build_global_interleave_token_labels(self, n_vars: int) -> List[str]:
        labels: List[str] = []
        for var_idx in range(n_vars):
            labels.append(f'v{var_idx + 1}')
            for patch_idx in range(self.patch_num):
                labels.append(f'c{var_idx + 1}_p{patch_idx + 1}')
        return labels

    def _build_channel_patch_global_variate_token_labels(self, n_vars: int) -> List[str]:
        labels = [f'own_patch_{patch_idx + 1}' for patch_idx in range(self.patch_num)]
        labels.extend(f'v{var_idx + 1}' for var_idx in range(n_vars))
        return labels

    def _build_channel_patch_latent_token_labels(self) -> List[str]:
        token_prefix = 'slot' if self.variate_compression_mode == 'slot_attention_latent' else 'latent'
        labels = [f'own_patch_{patch_idx + 1}' for patch_idx in range(self.patch_num)]
        labels.extend(f'{token_prefix}_{latent_idx + 1}' for latent_idx in range(self.num_latent_tokens))
        return labels

    def _build_patch_position_emb(
        self,
        n_vars: int,
        sequence_length: int,
        patch_position_mask: Tensor,
        patch_token_slice: slice,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        patch_position_emb = torch.zeros(
            (1, n_vars, sequence_length, self.d_model),
            device=device,
            dtype=dtype,
        )
        patch_position_values = self.patch_position_embedding(torch.arange(self.patch_num, device=device))
        patch_position_emb[:, :, patch_token_slice, :] = patch_position_values.view(1, 1, self.patch_num, self.d_model)
        return patch_position_emb * patch_position_mask.unsqueeze(-1).to(dtype)

    def _build_restricted_attn_mask(self, sequence_length: int, device: torch.device) -> Tensor:
        assert self.input_mode == 'global_interleave', (
            f"Restricted mask only applies to global_interleave, got {self.input_mode}"
        )
        channel_block_ids = torch.arange(self.n_vars, device=device, dtype=torch.long).repeat_interleave(self.global_interleave_tokens)
        assert channel_block_ids.shape[0] == sequence_length, (
            f"Unexpected restricted mask length: got {channel_block_ids.shape[0]}, expected {sequence_length}"
        )
        return channel_block_ids.unsqueeze(0).ne(channel_block_ids.unsqueeze(1))

    def _resolve_attn_mask(self, sequence_length: int, device: torch.device) -> Optional[Tensor]:
        attn_mask = None
        if self.interaction_mode == 'restricted':
            attn_mask = self._build_restricted_attn_mask(sequence_length, device)

        if self.base_attn_mask is None:
            return attn_mask

        base_attn_mask = self.base_attn_mask.to(device)
        if base_attn_mask.shape[-2:] != (sequence_length, sequence_length):
            raise ValueError(
                f'Base attention mask shape {tuple(base_attn_mask.shape)} is incompatible with sequence length {sequence_length}'
            )
        if attn_mask is None:
            return base_attn_mask

        if base_attn_mask.dtype != torch.bool:
            raise ValueError('PatchTST_VarToken restricted interaction only supports combining with bool attn_mask')
        if base_attn_mask.dim() == 3 and attn_mask.dim() == 2:
            attn_mask = attn_mask.unsqueeze(0)
        return base_attn_mask | attn_mask

    def _collect_attention_maps(self) -> Optional[Tensor]:
        attention_maps = []
        for layer in self.encoder.layers:
            attn = getattr(layer, 'attn', None)
            if attn is None:
                return None
            attention_maps.append(attn.detach().cpu())
        if not attention_maps:
            return None
        return torch.stack(attention_maps, dim=0)

    def _get_variable_embedding(self, variable_ids: Tensor, dtype: torch.dtype) -> Tensor:
        embedded = self.variable_embedding(variable_ids.clamp(min=0))
        return embedded * variable_ids.ge(0).unsqueeze(-1).to(dtype)

    def _build_compression_metadata(self) -> Dict[str, object]:
        metadata = {
            'variate_compression_mode': self.variate_compression_mode,
            'num_latent_tokens': self.num_latent_tokens,
            'latent_diversity_loss': self.latent_diversity_loss,
            'latent_prediction_usage': self.latent_prediction_usage,
        }
        if self.variate_compression_mode == 'slot_attention_latent':
            metadata.update(
                {
                    'slot_num_iterations': self.slot_num_iterations,
                    'slot_eps': self.slot_eps,
                    'slot_balance_weight': self.slot_balance_weight,
                }
            )
        if self.variate_compression_mode == 'perceiver_latent':
            metadata['perceiver_refinement_layers'] = self.perceiver_refinement_layers
        return metadata

    def _compute_latent_bank(self, variate_tokens: Tensor) -> Tuple[Tensor, Dict[str, object]]:
        if self.variate_compression_mode == 'slot_attention_latent':
            if self.slot_attention_latent is None:
                raise RuntimeError('slot_attention_latent compressor is not initialized')
            slot_output = self.slot_attention_latent(variate_tokens)
            return slot_output['slots'], slot_output
        if self.variate_compression_mode == 'perceiver_latent':
            if self.perceiver_latent is None:
                raise RuntimeError('perceiver_latent compressor is not initialized')
            perceiver_output = self.perceiver_latent(variate_tokens)
            return perceiver_output['latents'], perceiver_output

        flattened_variates = variate_tokens.reshape(variate_tokens.shape[0], -1)
        flattened_variates = self.flattened_variate_norm(flattened_variates)
        latent_id_emb = self.latent_id_embedding(
            torch.arange(self.num_latent_tokens, device=variate_tokens.device)
        ).unsqueeze(0)

        if self.variate_compression_mode == 'concat_mlp_latent':
            latent_tokens = torch.stack(
                [generator(flattened_variates) for generator in self.concat_latent_generators],
                dim=1,
            )
        elif self.variate_compression_mode == 'shared_trunk_latent':
            shared_features = self.shared_latent_trunk(flattened_variates)
            latent_tokens = torch.stack(
                [head(shared_features) for head in self.shared_latent_heads],
                dim=1,
            )
        else:
            raise ValueError(f'Unexpected variate_compression_mode while computing latent bank: {self.variate_compression_mode}')

        return latent_tokens + latent_id_emb, {}

    def _compute_latent_diversity_losses(self, latent_tokens: Tensor) -> Dict[str, Tensor]:
        if self.latent_diversity_loss == 'none':
            return {}

        normalized_latents = F.normalize(latent_tokens, dim=-1)
        gram_matrix = torch.matmul(normalized_latents, normalized_latents.transpose(1, 2))
        off_diagonal_mask = 1.0 - torch.eye(self.num_latent_tokens, device=latent_tokens.device).unsqueeze(0)
        orth_loss = (gram_matrix * off_diagonal_mask).pow(2).mean()

        if self.latent_diversity_loss == 'orth':
            return {
                'latent_diversity_loss': orth_loss,
                'latent_orth_loss': orth_loss,
            }

        normalized_for_variance = F.layer_norm(latent_tokens, (self.d_model,))
        batch_variance = normalized_for_variance.var(dim=0, unbiased=False)
        variance_floor_loss = torch.relu(self.latent_variance_floor - batch_variance).mean()
        total_loss = orth_loss + variance_floor_loss
        return {
            'latent_diversity_loss': total_loss,
            'latent_orth_loss': orth_loss,
            'latent_variance_floor_loss': variance_floor_loss,
        }

    def _compute_slot_balance_loss(self, slot_assignments: Tensor) -> Tensor:
        slot_usage = slot_assignments.mean(dim=(0, 1))
        uniform_usage = torch.full_like(slot_usage, 1.0 / self.num_latent_tokens)
        return (slot_usage - uniform_usage).pow(2).mean()

    def get_attention_payload(self) -> Optional[Dict[str, object]]:
        if self.last_attention_maps is None or self.last_token_metadata is None:
            return None
        return {
            'attention_maps': self.last_attention_maps,
            **self.last_token_metadata,
        }

    def get_auxiliary_losses(self) -> Dict[str, Tensor]:
        return self.last_auxiliary_losses

    def _forward_global_interleave(self, context_z: Tensor, patch_tokens: Tensor, variate_tokens: Tensor) -> Tensor:
        self.last_auxiliary_losses = {}

        bs, n_vars, _ = context_z.shape
        token_type_ids, variable_ids, patch_position_ids, patch_position_mask = self._build_global_interleave_metadata(
            n_vars,
            context_z.device,
        )
        value_tokens = torch.cat([variate_tokens.unsqueeze(2), patch_tokens], dim=2)
        assert value_tokens.shape == (bs, n_vars, self.global_interleave_tokens, self.d_model), (
            f"Unexpected interleaved token shape: got {value_tokens.shape}, expected {(bs, n_vars, self.global_interleave_tokens, self.d_model)}"
        )

        token_type_emb = self.token_type_embedding(token_type_ids)
        variable_emb = self.variable_embedding(variable_ids)
        patch_position_emb = self._build_patch_position_emb(
            n_vars=n_vars,
            sequence_length=self.global_interleave_tokens,
            patch_position_mask=patch_position_mask,
            patch_token_slice=slice(1, None),
            device=context_z.device,
            dtype=value_tokens.dtype,
        )

        tokens = value_tokens + token_type_emb + variable_emb + patch_position_emb
        tokens = self.dropout(tokens)
        assert tokens.shape == (bs, n_vars, self.global_interleave_tokens, self.d_model), (
            f"Unexpected token tensor shape after embeddings: got {tokens.shape}, expected {(bs, n_vars, self.global_interleave_tokens, self.d_model)}"
        )

        encoder_input = tokens.contiguous().reshape(bs, n_vars * self.global_interleave_tokens, self.d_model)
        assert encoder_input.shape == (bs, self.total_tokens, self.d_model), (
            f"Unexpected encoder input shape: got {encoder_input.shape}, expected {(bs, self.total_tokens, self.d_model)}"
        )

        attn_mask = self._resolve_attn_mask(self.total_tokens, context_z.device)
        if attn_mask is not None:
            assert attn_mask.shape[-2:] == (self.total_tokens, self.total_tokens), (
                f"Unexpected attention mask shape: got {attn_mask.shape}, expected (*, {self.total_tokens}, {self.total_tokens})"
            )
        encoded_tokens = self.encoder(encoder_input, attn_mask=attn_mask)
        assert encoded_tokens.shape == (bs, self.total_tokens, self.d_model), (
            f"Unexpected encoder output shape: got {encoded_tokens.shape}, expected {(bs, self.total_tokens, self.d_model)}"
        )

        encoded_tokens = encoded_tokens.contiguous().reshape(bs, n_vars, self.global_interleave_tokens, self.d_model)
        assert encoded_tokens.shape == (bs, n_vars, self.global_interleave_tokens, self.d_model), (
            f"Unexpected reshaped encoder output: got {encoded_tokens.shape}, expected {(bs, n_vars, self.global_interleave_tokens, self.d_model)}"
        )

        self.last_token_metadata = {
            'token_type_ids': token_type_ids.reshape(-1).detach().cpu(),
            'variable_ids': variable_ids.reshape(-1).detach().cpu(),
            'patch_position_ids': patch_position_ids.reshape(-1).detach().cpu(),
            'patch_position_mask': patch_position_mask.reshape(-1).detach().cpu(),
            'token_labels': self._build_global_interleave_token_labels(n_vars),
            'n_vars': n_vars,
            'patch_num': self.patch_num,
            'num_tokens_per_var': self.global_interleave_tokens,
            'input_mode': self.input_mode,
            'interaction_mode': self.interaction_mode,
            'prediction_token_usage': self.prediction_token_usage,
            'sequence_mode_note': 'all patches + all variates in one global sequence',
        }
        self.last_attention_maps = self._collect_attention_maps() if self.store_attn else None
        return encoded_tokens

    def _forward_channel_patch_global_variate_raw(self, context_z: Tensor, patch_tokens: Tensor, variate_tokens: Tensor) -> Tensor:
        self.last_auxiliary_losses = {}

        bs, n_vars, _ = context_z.shape
        per_channel_sequence_length = self.patch_num + n_vars
        assert per_channel_sequence_length == self.channel_patch_global_variate_tokens, (
            f"Unexpected channel_patch_global_variate sequence length: got {per_channel_sequence_length}, expected {self.channel_patch_global_variate_tokens}"
        )

        token_type_ids, variable_ids, patch_position_ids, patch_position_mask = self._build_channel_patch_global_variate_metadata(
            n_vars,
            context_z.device,
        )
        all_variate_tokens = variate_tokens.unsqueeze(1).expand(bs, n_vars, n_vars, self.d_model)
        value_tokens = torch.cat([patch_tokens, all_variate_tokens], dim=2)
        assert value_tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected channel_patch_global_variate token shape: got {value_tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        token_type_emb = self.token_type_embedding(token_type_ids)
        variable_emb = self.variable_embedding(variable_ids)
        patch_position_emb = self._build_patch_position_emb(
            n_vars=n_vars,
            sequence_length=per_channel_sequence_length,
            patch_position_mask=patch_position_mask,
            patch_token_slice=slice(0, self.patch_num),
            device=context_z.device,
            dtype=value_tokens.dtype,
        )

        tokens = value_tokens + token_type_emb + variable_emb + patch_position_emb
        tokens = self.dropout(tokens)
        assert tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected token tensor shape after embeddings: got {tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        encoder_input = tokens.contiguous().reshape(bs * n_vars, per_channel_sequence_length, self.d_model)
        assert encoder_input.shape == (bs * n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected per-channel encoder input shape: got {encoder_input.shape}, expected {(bs * n_vars, per_channel_sequence_length, self.d_model)}"
        )
        attn_mask = self._resolve_attn_mask(per_channel_sequence_length, context_z.device)
        if attn_mask is not None:
            assert attn_mask.shape[-2:] == (per_channel_sequence_length, per_channel_sequence_length), (
                f"Unexpected attention mask shape: got {attn_mask.shape}, expected (*, {per_channel_sequence_length}, {per_channel_sequence_length})"
            )

        encoded_tokens = self.encoder(encoder_input, attn_mask=attn_mask)
        assert encoded_tokens.shape == (bs * n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected per-channel encoder output shape: got {encoded_tokens.shape}, expected {(bs * n_vars, per_channel_sequence_length, self.d_model)}"
        )
        encoded_tokens = encoded_tokens.contiguous().reshape(bs, n_vars, per_channel_sequence_length, self.d_model)
        assert encoded_tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected reshaped per-channel encoder output: got {encoded_tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        self.last_token_metadata = {
            'token_type_ids': token_type_ids.squeeze(0).detach().cpu(),
            'variable_ids': variable_ids.squeeze(0).detach().cpu(),
            'patch_position_ids': patch_position_ids.squeeze(0).detach().cpu(),
            'patch_position_mask': patch_position_mask.squeeze(0).detach().cpu(),
            'target_channel_ids': torch.arange(n_vars, dtype=torch.long).detach().cpu(),
            'token_labels': self._build_channel_patch_global_variate_token_labels(n_vars),
            'n_vars': n_vars,
            'patch_num': self.patch_num,
            'num_tokens_per_var': per_channel_sequence_length,
            'input_mode': self.input_mode,
            'interaction_mode': self.interaction_mode,
            'prediction_token_usage': self.prediction_token_usage,
            'sequence_mode_note': 'own-channel patches + all-channel variates',
            'encoder_batch_expansion': 'batch_channel',
            **self._build_compression_metadata(),
        }
        self.last_attention_maps = self._collect_attention_maps() if self.store_attn else None
        return encoded_tokens

    def _forward_channel_patch_latent(self, context_z: Tensor, patch_tokens: Tensor, variate_tokens: Tensor) -> Tensor:
        bs, n_vars, _ = context_z.shape
        per_channel_sequence_length = self.patch_num + self.num_latent_tokens
        assert per_channel_sequence_length == self.compressed_channel_tokens, (
            f"Unexpected compressed sequence length: got {per_channel_sequence_length}, expected {self.compressed_channel_tokens}"
        )

        token_type_ids, variable_ids, patch_position_ids, patch_position_mask, latent_token_ids = self._build_channel_patch_latent_metadata(
            n_vars,
            context_z.device,
        )
        latent_tokens, compression_debug = self._compute_latent_bank(variate_tokens)
        auxiliary_losses = self._compute_latent_diversity_losses(latent_tokens)
        if self.variate_compression_mode == 'slot_attention_latent':
            slot_assignments = compression_debug.get('slot_assignments')
            if slot_assignments is None:
                raise RuntimeError('slot_attention_latent requires slot assignments for balance loss')
            auxiliary_losses['slot_balance_loss'] = self._compute_slot_balance_loss(slot_assignments)
        if 'latent_diversity_loss' in auxiliary_losses and 'slot_balance_loss' in auxiliary_losses:
            auxiliary_losses['total_aux_loss'] = auxiliary_losses['latent_diversity_loss'] + auxiliary_losses['slot_balance_loss']
        elif 'latent_diversity_loss' in auxiliary_losses:
            auxiliary_losses['total_aux_loss'] = auxiliary_losses['latent_diversity_loss']
        elif 'slot_balance_loss' in auxiliary_losses:
            auxiliary_losses['total_aux_loss'] = auxiliary_losses['slot_balance_loss']
        self.last_auxiliary_losses = auxiliary_losses
        all_latent_tokens = latent_tokens.unsqueeze(1).expand(bs, n_vars, self.num_latent_tokens, self.d_model)
        value_tokens = torch.cat([patch_tokens, all_latent_tokens], dim=2)
        assert value_tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected compressed token shape: got {value_tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        token_type_emb = self.token_type_embedding(token_type_ids)
        variable_emb = self._get_variable_embedding(variable_ids, value_tokens.dtype)
        patch_position_emb = self._build_patch_position_emb(
            n_vars=n_vars,
            sequence_length=per_channel_sequence_length,
            patch_position_mask=patch_position_mask,
            patch_token_slice=slice(0, self.patch_num),
            device=context_z.device,
            dtype=value_tokens.dtype,
        )

        tokens = value_tokens + token_type_emb + variable_emb + patch_position_emb
        tokens = self.dropout(tokens)
        assert tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected compressed token tensor after embeddings: got {tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        encoder_input = tokens.contiguous().reshape(bs * n_vars, per_channel_sequence_length, self.d_model)
        assert encoder_input.shape == (bs * n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected compressed encoder input shape: got {encoder_input.shape}, expected {(bs * n_vars, per_channel_sequence_length, self.d_model)}"
        )
        attn_mask = self._resolve_attn_mask(per_channel_sequence_length, context_z.device)
        if attn_mask is not None:
            assert attn_mask.shape[-2:] == (per_channel_sequence_length, per_channel_sequence_length), (
                f"Unexpected attention mask shape: got {attn_mask.shape}, expected (*, {per_channel_sequence_length}, {per_channel_sequence_length})"
            )

        encoded_tokens = self.encoder(encoder_input, attn_mask=attn_mask)
        assert encoded_tokens.shape == (bs * n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected compressed encoder output shape: got {encoded_tokens.shape}, expected {(bs * n_vars, per_channel_sequence_length, self.d_model)}"
        )
        encoded_tokens = encoded_tokens.contiguous().reshape(bs, n_vars, per_channel_sequence_length, self.d_model)
        assert encoded_tokens.shape == (bs, n_vars, per_channel_sequence_length, self.d_model), (
            f"Unexpected reshaped compressed encoder output: got {encoded_tokens.shape}, expected {(bs, n_vars, per_channel_sequence_length, self.d_model)}"
        )

        self.last_token_metadata = {
            'token_type_ids': token_type_ids.squeeze(0).detach().cpu(),
            'variable_ids': variable_ids.squeeze(0).detach().cpu(),
            'patch_position_ids': patch_position_ids.squeeze(0).detach().cpu(),
            'patch_position_mask': patch_position_mask.squeeze(0).detach().cpu(),
            'latent_token_ids': latent_token_ids.squeeze(0).detach().cpu(),
            'target_channel_ids': torch.arange(n_vars, dtype=torch.long).detach().cpu(),
            'token_labels': self._build_channel_patch_latent_token_labels(),
            'n_vars': n_vars,
            'patch_num': self.patch_num,
            'num_tokens_per_var': per_channel_sequence_length,
            'input_mode': self.input_mode,
            'interaction_mode': self.interaction_mode,
            'prediction_token_usage': self.prediction_token_usage,
            'sequence_mode_note': (
                'own-channel patches + slot-attention latent bank'
                if self.variate_compression_mode == 'slot_attention_latent'
                else (
                    'own-channel patches + perceiver latent bank (shared global summaries; '
                    'compressed all_tokens differs from legacy per-channel variate tokens)'
                    if self.variate_compression_mode == 'perceiver_latent'
                    else 'own-channel patches + compressed latent variates'
                )
            ),
            'encoder_batch_expansion': 'batch_channel',
            **self._build_compression_metadata(),
        }
        if self.variate_compression_mode == 'slot_attention_latent':
            slot_mean_usage = compression_debug.get('slot_mean_usage')
            if slot_mean_usage is not None:
                self.last_token_metadata['slot_mean_usage'] = slot_mean_usage.detach().cpu()
            slot_mean_norm = compression_debug.get('slot_mean_norm')
            if slot_mean_norm is not None:
                self.last_token_metadata['slot_mean_norm'] = float(slot_mean_norm.detach().cpu().item())
            slot_mean_norms = compression_debug.get('slot_mean_norms')
            if slot_mean_norms is not None:
                self.last_token_metadata['slot_mean_norms'] = slot_mean_norms.detach().cpu()
            slot_tensor_shape = compression_debug.get('slot_tensor_shape')
            if slot_tensor_shape is not None:
                self.last_token_metadata['slot_tensor_shape'] = list(slot_tensor_shape)
        if self.variate_compression_mode == 'perceiver_latent':
            latent_mean_norm = compression_debug.get('latent_mean_norm')
            if latent_mean_norm is not None:
                self.last_token_metadata['latent_mean_norm'] = float(latent_mean_norm.detach().cpu().item())
            latent_mean_norms = compression_debug.get('latent_mean_norms')
            if latent_mean_norms is not None:
                self.last_token_metadata['latent_mean_norms'] = latent_mean_norms.detach().cpu()
            latent_tensor_shape = compression_debug.get('latent_tensor_shape')
            if latent_tensor_shape is not None:
                self.last_token_metadata['latent_tensor_shape'] = list(latent_tensor_shape)
        self.last_attention_maps = self._collect_attention_maps() if self.store_attn else None
        return encoded_tokens

    def _forward_channel_patch_global_variate(self, context_z: Tensor, patch_tokens: Tensor, variate_tokens: Tensor) -> Tensor:
        if self.is_latent_compression_enabled:
            return self._forward_channel_patch_latent(context_z, patch_tokens, variate_tokens)
        return self._forward_channel_patch_global_variate_raw(context_z, patch_tokens, variate_tokens)

    def forward(self, context_z: Tensor, patches: Tensor) -> Tensor:
        # context_z: [bs, nvars, seq_len]
        # patches: [bs, nvars, patch_num, patch_len]
        bs, n_vars, seq_len = context_z.shape
        assert n_vars == self.n_vars, f"Unexpected variable count: got {n_vars}, expected {self.n_vars}"
        assert seq_len == self.context_window, f"Unexpected seq_len: got {seq_len}, expected {self.context_window}"
        assert patches.shape[:3] == (bs, n_vars, self.patch_num), (
            f"Unexpected patch tensor shape prefix: got {patches.shape[:3]}, expected {(bs, n_vars, self.patch_num)}"
        )
        assert patches.shape[-1] == self.patch_len, (
            f"Unexpected patch length: got {patches.shape[-1]}, expected {self.patch_len}"
        )

        patch_tokens = self.patch_value_embedding(patches)
        variate_tokens = self.variate_value_embedding(context_z)

        if self.input_mode == 'global_interleave':
            return self._forward_global_interleave(context_z, patch_tokens, variate_tokens)
        return self._forward_channel_patch_global_variate(context_z, patch_tokens, variate_tokens)
