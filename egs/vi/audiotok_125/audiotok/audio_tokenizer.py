import math
from contextlib import contextmanager
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from icefall.utils import make_pad_mask, torch_autocast

def _scaled_linear(in_features: int, out_features: int, initial_scale: float = 0.1, bias: bool = True) -> nn.Linear:
	"""Plain nn.Linear with a scaled-down initial magnitude -- matches icefall's
	scaling.py::ScaledLinear(initial_scale=0.1) at forward time (it is not a different layer,
	only gentler initial weights). Used for quantizer_in_proj/quantizer_out_proj because a real 
	training run hit a grad_scale collapse / inf loss with default nn.Linear init.
	"""
	lin = nn.Linear(in_features, out_features, bias=bias)
	with torch.no_grad():
		lin.weight *= initial_scale
		if bias:
			nn.init.uniform_(lin.bias, -0.1 * initial_scale, 0.1 * initial_scale)
	return lin

class _FSQ(nn.Module):
	"""Finite Scalar Quantization: a fixed grid per dimensiona, no learned codebook"""
	
	def __init__(self, levels: Sequence[int], eps: float = 1e-3):
		super().__init__()
		self.eps = eps
		levels_t = torch.tensor(levels, dtype=torch.float64)
		basis = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(levels_t[:-1], dim=0)])
		self.register_buffer("_levels", levels_t.to(torch.float32))
		self.register_buffer("_basis", basis.to(torch.int64))
	def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
		# Checkpoint averaging turns the float levels into e.g. 4.9999962, which
		# breaks the odd/even test below; levels are integers by definition.
		levels = torch.round(self._levels)
		half_l = (levels - 1) * (1 - self.eps) / 2
		offset = torch.where (levels % 2 == 1, torch.zeros_like(levels), torch.full_like(levels,0.5))
		shift = torch.tan(offset /half_l)
		bounded = torch.tanh(z + shift) * half_l - offset     # bound()
	

		rounded = torch.round(bounded)
		rounded = bounded + (rounded - bounded).detach()        # straight-through gradient
		half_width = torch.div(levels, 2, rounding_mode="floor")
		codes = rounded / half_width                          # quantize(), ~[-1,1] per dim

		zhat = codes * half_width + half_width                # _scale_and_shift()
		indexes = (zhat * self._basis).sum(dim=-1).round().to(torch.int64)   # codes_to_indexes()
		return codes, indexes


class LinearProjQuantizer(nn.Module):
	"""Wraps FSQ with a Linear projection in/out and a LayerNorm"""
	def __init__(self, input_dim:int, fsq_levels: Sequence[int]):
		super().__init__()
		codebook_dim = len(fsq_levels)
		self.layer_norm = nn.LayerNorm(input_dim)
		self.quantizer_in_proj = _scaled_linear(input_dim, codebook_dim, initial_scale=0.1)
		self.quantizer = _FSQ(fsq_levels)
		self.quantizer_out_proj = _scaled_linear(codebook_dim, input_dim, initial_scale=0.1)

	@torch.jit.ignore  # torch_autocast's **kwargs signature isn't TorchScript-scriptable
	def forward(self, x: Tensor, padding_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
		with torch_autocast(enabled=False):
			x = self.layer_norm(x.float())
			x = self.quantizer_in_proj(x)
			codes, indexes = self.quantizer(x)
			x_out = self.quantizer_out_proj(codes)
			x_out = x_out * padding_mask.unsqueeze(-1)
		return x_out, codes, indexes
class _FeedForwardHalfStep(nn.Module):
	"""Pre-LN feed-forward with a 0.5 residual weight (Conformer "macaron" FF)"""
	
	def __init__(self, dim: int, ffn_dim: int):
		super().__init__()
		self.norm = nn.LayerNorm(dim)
		self.linear1 = nn.Linear(dim, ffn_dim)
		self.linear2 = nn.Linear(ffn_dim, dim)

	def forward(self, x: Tensor) -> Tensor:
		y = self.norm(x)
		y = self.linear2(F.silu(self.linear1(y)))
		return x + 0.5 * y

def _offline_attn_bias(valid: Tensor, left_context: int, right_context: int) -> Tensor:
	N, T = valid.shape
	is_pad = ~valid
	mask = is_pad[:, None, :, None] | is_pad[:, None, None, :]
	idx = torch.arange(T, device=valid.device)
	left_mask = idx[:, None] > (idx + left_context)[None, :]
	right_mask = idx[:, None] < (idx - right_context)[None, :]
	mask = mask | left_mask[None, None] | right_mask[None, None]
	return mask.to(torch.float32) * -1.0e9


def _streaming_attn_bias(cache_len: int, query_len: int, key_len : int, left_context: int, right_context: int, device: torch.device) -> Tensor:
	q_idx = torch.arange(query_len, device=device) + cache_len
	k_idx = torch.arange(key_len, device=device)
	left_mask = k_idx[None, :] < (q_idx - left_context)[:, None]
	right_mask = k_idx[None, :] > (q_idx + right_context)[:, None]
	mask = left_mask | right_mask
	return (mask.to(torch.float32) * -1.0e9)[None, None, :, :]



class WindowedSelfAttention(nn.Module):
	"""Pre-LN multi-head self-attention with an additive sliding-window + padding bias,
	using F.scaled_dot_product_attention in place of manuel matmul/softmax/matmul.
	"""
	def __init__(self, dim: int, num_heads: int, left_context: int, right_context: int):
		super().__init__()
		assert dim % num_heads == 0
		self.num_heads = num_heads
		self.head_dim = dim // num_heads
		self.left_context = left_context
		self.right_context = right_context
		self.norm = nn.LayerNorm(dim)
		self.qkv_proj = nn.Linear(dim, 3 * dim, bias = True)
		self.out_proj = nn.Linear(dim, dim)
		# PerDimScale: learned elementwise scale on queries, zeros-init so the effective scale
		# starts at 1/sqrt(head_dim)
		self.query_scale = nn.Parameter(torch.zeros(self.head_dim))

	def _scale(self) -> Tensor:
		return (1.0 / math.sqrt(self.head_dim)) * torch.sigmoid(self.query_scale) * 2.0

	def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
		N, T, D = x.shape
		y = self.norm(x)
		q, k, v = self.qkv_proj(y).view(N, T, 3, self.num_heads, self.head_dim).unbind(dim=2)
		q, k, v = (t.transpose(1,2) for t in (q, k, v))
		q = q * self._scale()			# per-head-dim scale: not expressible via
		out = F.scaled_dot_product_attention(q, k, v, attn_bias, scale=1.0) # SDPA's own scalar `scale=`, so pre-applied here and scale = 1.0 passed to SDPA
		out = out.transpose(1,2).reshape(N,T,D)
		return x + self.out_proj(out)

	def streaming_forward(self, x: Tensor, attn_bias: Tensor, cached_key: Tensor, cached_val: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
		N, T, D = x.shape
		y = self.norm(x)
		q, k, v = self.qkv_proj(y).view(N, T, 3, self.num_heads, self.head_dim).unbind(dim=2)
		k_ext = torch.cat([cached_key, k], dim=1)       # (N, left_context + T_chunk, H, Dh)
		v_ext = torch.cat([cached_val, v], dim=1)        
		new_cached_key = k_ext[:, -self.left_context:]   # slice back down to exactly left_context
		new_cached_val = v_ext[:, -self.left_context:]
		q, k_ext, v_ext = (t.transpose(1,2) for t in (q, k_ext, v_ext))
		q = q * self._scale()
		out = F.scaled_dot_product_attention(q, k_ext, v_ext, attn_mask=attn_bias, scale=1.0)
		out = out.transpose(1,2).reshape(N, T, D)
		return x + self.out_proj(out), new_cached_key, new_cached_val

	def get_init_state(self, batch_size: int, device: torch.device) -> Tuple[Tensor, Tensor]:
		cached_key = torch.zeros(batch_size, self.left_context, self.num_heads, self.head_dim, device=device)
		return cached_key, torch.zeros_like(cached_key)

class LConvLayer(nn.Module):
	"""Lightweight conv module, causal (left-padded by kernel_size-1), GLU-gated via F.glu in place of a manuel a*sigmoid(b)
	"""

	def __init__(self, dim: int, kernel_size: int = 5):
		super().__init__()
		self.dim = dim
		self.kernel_size = kernel_size
		self.linear1_norm = nn.LayerNorm(dim)
		self.linear1_a = nn.Linear(dim, dim)
		self.linear1_b = nn.Linear(dim, dim)
		self.conv = nn.Conv1d(dim, dim, kernel_size, padding=0, groups=dim, bias=False)
		self.conv_norm = nn.LayerNorm(dim)	
		self.linear2 = nn.Linear(dim, dim)
	
	def _gate(self, y: Tensor, valid: Tensor) -> Tensor:
		ab = torch.cat([self.linear1_a(y), self.linear1_b(y)], dim = -1)   # [a,b] side by side
		return F.glu(ab, dim=-1) * valid.unsqueeze(-1)	                  # == a * sigmoid(b)


	def forward(self, x: Tensor, valid: Tensor) -> Tensor:
		"""Offline causal conv: left-pad by kernel_size-1, equivalent to a zero cache."""
		skip = x
		y = self._gate(self.linear1_norm(x), valid).transpose(1, 2)
		y = F.pad(y, (self.kernel_size - 1, 0))
		y = self.conv(y).transpose(1, 2)
		y = F.silu(self.conv_norm(y))
		return skip + self.linear2(y)

	def streaming_forward(self, x: Tensor, valid: Tensor, cache: Tensor) -> Tuple[Tensor, Tensor]:
		"""Chunked causal conv. ``cache`` is (N, dim, kernel_size-1)."""
		skip = x
		y = self._gate(self.linear1_norm(x), valid).transpose(1, 2)
		y = torch.cat([cache, y], dim=2)
		new_cache = y[:, :, -(self.kernel_size - 1) :]
		y = self.conv(y).transpose(1, 2)
		y = F.silu(self.conv_norm(y))
		return skip + self.linear2(y), new_cache

 
	def get_init_state(self, batch_size: int, device: torch.device) -> Tensor:
		return torch.zeros(batch_size, self.dim, self.kernel_size -1 , device=device)


class ConformerLayer(nn.Module):
	""" ff_start -> self_attention -> lvonc -> ffn_end -> norm """

	def __init__(self, dim: int, num_heads: int, ffn_dim: Optional[int] = None, conv_kernel_size: int = 5, left_context: int = 128, right_context: int = 0,):
		super().__init__()
		ffn_dim = ffn_dim or 4 * dim
		self.ff_start = _FeedForwardHalfStep(dim, ffn_dim)
		self.self_attention = WindowedSelfAttention(dim, num_heads, left_context, right_context)
		self.lconv = LConvLayer(dim, conv_kernel_size)
		self.ff_end = _FeedForwardHalfStep(dim, ffn_dim)
		self.norm = nn.LayerNorm(dim)


	def forward(self, x:Tensor, valid: Tensor, attn_bias: Tensor) -> Tensor:
		x = self.ff_start(x)
		x = self.self_attention(x, attn_bias)
		x = self.lconv(x, valid)
		x = self.ff_end(x)
		return self.norm(x)

	def streaming_forward(self, x: Tensor, valid: Tensor, attn_bias: Tensor, state: Tuple[Tensor, Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor, Tensor]]:
		cached_key, cached_val, cached_conv, cache_valid = state
		x = self.ff_start(x)
		x, cached_key, cached_val = self.self_attention.streaming_forward(x, attn_bias, cached_key, cached_val)
		x, cached_conv = self.lconv.streaming_forward(x, valid, cached_conv)
		x = self.ff_end(x)
		x = self.norm(x)
		# cache_valid counts real (non-initial-zero) frames already stored, capped at left context.
		n_new = valid.to(torch.int64).sum(dim=1)
		cache_valid = torch.clamp(
			cache_valid + n_new, max=self.self_attention.left_context
		)
		return x, (cached_key, cached_val, cached_conv, cache_valid)


	def get_init_state(self, batch_size: int, device: torch.device) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
		cached_key, cached_val = self.self_attention.get_init_state(batch_size, device)
		cache_valid = torch.zeros(batch_size, dtype=torch.int64, device=device)
		return cached_key, cached_val, self.lconv.get_init_state(batch_size, device), cache_valid



class RepeatedConformerLayer(nn.Module):
	""" A stack of `num_layers` independent ConfirmerLayer instances."""

	def __init__(self, dim: int, num_layers: int, num_heads: int, ffn_dim: Optional[int] = None, conv_kernel_size: int = 5, left_context: int = 128, right_context: int = 0,):
		super().__init__()
		self.layers = nn.ModuleList(
			[
				ConformerLayer(dim, num_heads, ffn_dim, conv_kernel_size, left_context, right_context)
				for _ in range(num_layers)
			]
		)
		self.left_context = left_context
		self.right_context = right_context


	def forward(self, x: Tensor, valid: Tensor) -> Tensor:
		attn_bias = _offline_attn_bias(valid, self.left_context, self.right_context)
		for layer in self.layers:
			x = layer(x, valid, attn_bias)
		return x * valid.unsqueeze(-1)


	def streaming_forward(self, x: Tensor, valid: Tensor, states: list) -> Tuple[Tensor, list]:
		T = x.shape[1]
		new_states = []
		for layer, state in zip(self.layers, states):
			cache_len = state[0].shape[1]
			attn_bias = _streaming_attn_bias(cache_len, T, cache_len + T, self.left_context, self.right_context, x.device)
			# Initial cache slots are zeros, not real past frames. Mask them so a
			# chunked streaming pass matches the offline forward once they fill.
			cache_valid = state[3]
			stale = torch.arange(cache_len, device=x.device)[None, :] < (
				cache_len - cache_valid
			).unsqueeze(1)
			key_invalid = F.pad(stale, (0, T), value=False)
			pad_keys = F.pad(~valid, (cache_len, 0), value=False)
			key_invalid = key_invalid | pad_keys
			attn_bias = attn_bias + key_invalid[:, None, None, :].to(attn_bias.dtype) * -1.0e9
			x, new_state = layer.streaming_forward(x, valid, attn_bias, state)
			new_states.append(new_state)
		return x * valid.unsqueeze(-1), new_states
	def get_init_state(self, batch_size: int, device: torch.device) -> list:
		return [layer.get_init_state(batch_size, device) for layer in self.layers]




def _repeat_last_valid(x: Tensor, x_lens: Tensor, total_len: int) -> Tensor:
	"""Right-pad (N, T, D) to total_len and replace every frame at or after x_lens
	with the last valid frame, so padding never leaks into a token."""
	N, T, D = x.shape
	if total_len > T:
		x = F.pad(x, (0, 0, 0, total_len - T))
	t = torch.arange(total_len, device=x.device)
	last = (x_lens - 1).clamp(min=0)
	src = torch.minimum(t[None, :], last[:, None])
	return torch.gather(x, 1, src.unsqueeze(-1).expand(N, total_len, D))


class TokenDownsample(nn.Module):
	"""Causal strided conv from the encoder rate to the token rate (stride ds).

	kernel == ds: non-overlapping pairs, implemented as concat + Linear (same as
	Conv1d(kernel=ds, stride=ds)); no streaming cache.
	kernel > ds: Conv1d(kernel, stride=ds) with kernel - ds frames of left zero
	padding; streaming carries those frames in a cache of shape (N, D, kernel - ds).
	Both start as the mean of the current ds frames.
	"""

	def __init__(self, dim: int, ds: int, kernel: int):
		super().__init__()
		if ds < 2:
			raise ValueError(f"downsample must be >= 2, got {ds}")
		if kernel < ds:
			raise ValueError(f"downsample kernel {kernel} must be >= downsample {ds}")
		self.dim = dim
		self.ds = ds
		self.kernel = kernel
		self.cache_len = kernel - ds
		eye = torch.eye(dim) / ds
		if self.cache_len == 0:
			self.proj = nn.Linear(ds * dim, dim)
			with torch.no_grad():
				self.proj.weight.copy_(eye.repeat(1, ds))
				self.proj.bias.zero_()
		else:
			self.conv = nn.Conv1d(dim, dim, kernel, stride=ds)
			with torch.no_grad():
				self.conv.weight.zero_()
				for j in range(self.cache_len, kernel):
					self.conv.weight[:, :, j].copy_(eye)
				self.conv.bias.zero_()

	def out_lens(self, x_lens: Tensor) -> Tensor:
		return (x_lens + self.ds - 1) // self.ds

	def _resample(self, x: Tensor, cache: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
		N, T, D = x.shape
		if self.cache_len == 0:
			return self.proj(x.reshape(N, T // self.ds, self.ds * D)), None
		y = x.transpose(1, 2)
		if cache is None:
			y = F.pad(y, (self.cache_len, 0))
		else:
			y = torch.cat([cache.to(y.dtype), y], dim=2)
		new_cache = y[:, :, -self.cache_len :]
		return self.conv(y).transpose(1, 2), new_cache

	def forward(self, x: Tensor, x_lens: Tensor) -> Tensor:
		total = -(-x.size(1) // self.ds) * self.ds
		y, _ = self._resample(_repeat_last_valid(x, x_lens, total), None)
		return y

	def streaming_forward(self, x: Tensor, x_lens: Tensor, cache: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
		assert x.size(1) % self.ds == 0, (
			f"streaming chunk of {x.size(1)} encoder frames is not a multiple of {self.ds}"
		)
		return self._resample(_repeat_last_valid(x, x_lens, x.size(1)), cache)

	def get_init_state(self, batch_size: int, device: torch.device) -> Tensor:
		return torch.zeros(batch_size, self.dim, self.cache_len, device=device)


class TokenUpsample(nn.Module):
	"""Token rate back to the encoder rate: repeat each token ds times plus a
	per-phase Linear (same as ConvTranspose1d(kernel=ds, stride=ds)). The Linear
	starts at zero, so the output starts as a plain repeat."""

	def __init__(self, dim: int, ds: int):
		super().__init__()
		self.ds = ds
		self.proj = nn.Linear(dim, ds * dim)
		with torch.no_grad():
			self.proj.weight.zero_()
			self.proj.bias.zero_()

	def forward(self, x: Tensor, out_len: int) -> Tensor:
		N, T, D = x.shape
		y = x.repeat_interleave(self.ds, dim=1) + self.proj(x).reshape(N, T * self.ds, D)
		return y[:, :out_len]


class AudioTokenizerBottleneck(nn.Module):
	"""
	Drop-in rebuild of audio tokenizer -- same constructor, same forwards/streaming_forward/get_init_state signatures same state_dict() key structure

	With downsample > 1 the quantizer and conformer run at encoder_rate / downsample:
	indexes are at the token rate, embeds are upsampled back to the encoder rate so
	encoder_out_lens is unchanged. downsample == 1 keeps the original 25 Hz module
	(and state_dict) exactly.
	"""
	

	def __init__(
		self,
		dim: int,
		fsq_levels: Sequence[int],
		num_conformer_layers: int,
		conformer_heads: int,
		left_context: int,
		right_context: int,
		quant_skip_prob_start: float = 0.0,
		quant_skip_prob_end: float = 0.0,
		quant_skip_prob_warmup_batches: int = 1,
		stop_gradient_from_quantizer: bool = False,
		downsample: int = 1,
		downsample_kernel: Optional[int] = None,
	):
		super().__init__()
		self.downsample = downsample
		if downsample > 1:
			kernel = downsample if downsample_kernel is None else downsample_kernel
			self.down = TokenDownsample(dim, downsample, kernel)
			self.up = TokenUpsample(dim, downsample)
		else:
			self.down = None
			self.up = None
		self.has_down_cache = self.down is not None and self.down.cache_len > 0
		self.quantizer = LinearProjQuantizer(input_dim=dim, fsq_levels=fsq_levels)
		self.conformer = (
			RepeatedConformerLayer(
				dim, num_conformer_layers, conformer_heads,
				left_context=left_context, right_context=right_context,
			)
			if num_conformer_layers > 0
			else None
		)
		self.quant_skip_prob_start = quant_skip_prob_start
		self.quant_skip_prob_end = quant_skip_prob_end
		self.quant_skip_warmup_batches = max(quant_skip_prob_warmup_batches, 1)
		self.stop_gradient_from_quantizer = stop_gradient_from_quantizer
		self.batch_count = 0
		# WER ablation: when True, pass the encoder output through unchanged
		# (the quant-skip bypass) even in eval mode.
		self.bypass_quantizer = False
	def _current_quant_skip_prob(self) -> float:
		if self.quant_skip_prob_start == self.quant_skip_prob_end:
			return self.quant_skip_prob_start
		frac = min(float(self.batch_count) / self.quant_skip_warmup_batches, 1.0)
		return self.quant_skip_prob_start + frac * (self.quant_skip_prob_end - self.quant_skip_prob_start)


	def token_lens(self, x_lens: Tensor) -> Tensor:
		"""Number of tokens for x_lens encoder frames."""
		if self.down is None:
			return x_lens
		return self.down.out_lens(x_lens)

	def forward(self, x: Tensor, x_lens: Tensor) -> Tuple[Tensor, Tensor]:
		"""x: (N, T, D) encoder frames. Returns embeds (N, T, D) at the encoder rate
		and indexes (N, ceil(T / downsample)) at the token rate."""
		enc_len = x.size(1)
		if self.down is not None:
			x = self.down(x, x_lens)
		tok_lens = self.token_lens(x_lens)
		padding_mask = ~make_pad_mask(tok_lens, max_len=x.size(1))
		skip_quantizer = self.bypass_quantizer or (
			self.training and bool(torch.rand(()) < self._current_quant_skip_prob())
		)
		if skip_quantizer:
			audio_embeds = x * padding_mask.unsqueeze(-1)
			indexes = x.new_full(x.shape[:2], -1, dtype=torch.int64)
		else:
			audio_embeds, _codes, indexes = self.quantizer(x, padding_mask) 
			if self.stop_gradient_from_quantizer:
				audio_embeds = audio_embeds.detach()
		if self.conformer is not None:
			audio_embeds = self.conformer(audio_embeds, padding_mask)
		if self.up is not None:
			enc_valid = ~make_pad_mask(x_lens, max_len=enc_len)
			audio_embeds = self.up(audio_embeds, enc_len) * enc_valid.unsqueeze(-1)
		return audio_embeds, indexes


	def streaming_forward(self, x: Tensor, x_lens: Tensor, states: list) -> Tuple[Tensor, Tensor, list]:
		"""states: per-layer conformer tuples, plus a trailing (down_cache,) when
		has_down_cache. The chunk length must be a multiple of downsample."""
		enc_len = x.size(1)
		layer_states = states
		down_cache: Optional[Tensor] = None
		if self.has_down_cache:
			layer_states = states[:-1]
			down_cache = states[-1][0]
		if self.down is not None:
			x, down_cache = self.down.streaming_forward(x, x_lens, down_cache)
		tok_lens = self.token_lens(x_lens)
		padding_mask = ~make_pad_mask(tok_lens, max_len=x.size(1))
		if self.bypass_quantizer:
			audio_embeds = x * padding_mask.unsqueeze(-1)
			indexes = x.new_full(x.shape[:2], -1, dtype=torch.int64)
		else:
			audio_embeds, _codes, indexes = self.quantizer(x, padding_mask)
			if self.stop_gradient_from_quantizer:
				audio_embeds = audio_embeds.detach()
		if self.conformer is not None:
			audio_embeds, layer_states = self.conformer.streaming_forward(audio_embeds, padding_mask, layer_states)
		if self.up is not None:
			enc_valid = ~make_pad_mask(x_lens, max_len=enc_len)
			audio_embeds = self.up(audio_embeds, enc_len) * enc_valid.unsqueeze(-1)
		new_states = list(layer_states)
		if self.has_down_cache:
			new_states.append((down_cache,))
		return audio_embeds, indexes, new_states

	def codebook_size(self) -> int:
		levels = self.quantizer.quantizer._levels.tolist()
		size = 1
		for level in levels:
			size *= int(round(level))
		return size

	def get_init_state(self, batch_size: int, device: torch.device) -> list:
		states = [] if self.conformer is None else self.conformer.get_init_state(batch_size, device)
		if self.has_down_cache:
			states.append((self.down.get_init_state(batch_size, device),))
		return states



# Tokenizer state layout: one (cached_key, cached_val, cached_conv, cache_valid)
# tuple per conformer layer, then a trailing (down_cache,) when has_down_cache.
TOK_TENSORS_PER_LAYER = 4


def flatten_states(states: list) -> List[Tensor]:
	"""Tokenizer state list -> a flat tensor list for ONNX/jit export
	(layer tensors in order, down_cache last if present)."""
	flat: List[Tensor] = []
	for entry in states:
		if len(entry) not in (TOK_TENSORS_PER_LAYER, 1):
			raise ValueError(
				f"expected {TOK_TENSORS_PER_LAYER} tensors per layer or a 1-tuple down_cache, got {len(entry)}"
			)
		flat.extend(entry)
	return flat


def unflatten_states(flat: Sequence[Tensor], has_down_cache: bool = False) -> list:
	"""Inverse of flatten_states."""
	n_layer = len(flat) - 1 if has_down_cache else len(flat)
	if n_layer % TOK_TENSORS_PER_LAYER != 0:
		raise ValueError(
			f"tokenizer state length {len(flat)} does not match "
			f"{TOK_TENSORS_PER_LAYER} tensors per layer (has_down_cache={has_down_cache})"
		)
	step = TOK_TENSORS_PER_LAYER
	states = [tuple(flat[i : i + step]) for i in range(0, n_layer, step)]
	if has_down_cache:
		states.append((flat[-1],))
	return states


def stack_states(state_list: List[list]) -> list:
	"""
	Inverse of unstack_states: batch_size streams (each batch_size=1) state lists
	-> one batched list, concatenating every tensor on dim 0.
	"""

	if not state_list or not state_list[0]:
		return state_list[0] if state_list else []
	stacked = []
	for entry_idx in range(len(state_list[0])):
		n = len(state_list[0][entry_idx])
		stacked.append(
			tuple(torch.cat([s[entry_idx][j] for s in state_list], dim=0) for j in range(n))
		)
	return stacked

def unstack_states(states: list, batch_size: int) -> List[list]:
	""" Inverse of stack_states: split a batched state list back into one per-stream (batch_size=1) state list per stream.
	"""

	if not states:
		return [[] for _ in range(batch_size)]
	result: List[list] = [[] for _ in range(batch_size)]

	for entry in states:
		pieces = [t.chunk(batch_size, dim=0) for t in entry]
		for i in range(batch_size):
			result[i].append(tuple(p[i] for p in pieces))

	return result