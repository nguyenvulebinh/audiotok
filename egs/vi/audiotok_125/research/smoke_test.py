#!/usr/bin/env python3
"""No-training sanity check for audiotok_125. READ-ONLY for the agent.

For each tokenizer configuration (default: downsample 2 with kernel 2 and 4):
- build the model, load gipformer model.pt, assert only audio_tokenizer.* is missing
- apply the Stage-1 freeze, assert only audio_tokenizer.* requires grad
- one real batch (3 cuts of train_s1): forward, shape/length asserts, finite losses
- loss.backward(): tokenizer grads non-zero, frozen grads None. No optimizer step.

Run from egs/vi/audiotok_125 with PYTHONPATH=<icefall>:audiotok:
    CUDA_VISIBLE_DEVICES=1 python3 research/smoke_test.py
"""

import argparse
import logging
import math
import sys
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
RECIPE_DIR = RESEARCH_DIR.parent
sys.path.insert(0, str(RECIPE_DIR / "audiotok"))
sys.path.insert(0, str(RESEARCH_DIR))

import k2  # noqa: E402
import prepare_research as C  # noqa: E402
import sentencepiece as spm  # noqa: E402
import torch  # noqa: E402
from evaluate import pick_device  # noqa: E402
from lhotse import load_manifest_lazy  # noqa: E402
from torch.nn.utils.rnn import pad_sequence  # noqa: E402
from train import (  # noqa: E402
    add_model_arguments,
    apply_freeze_pretrained,
    get_model,
    get_params,
)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernels", type=str, default="2,4")
    parser.add_argument("--num-cuts", type=int, default=3)
    parser.add_argument("--cuts", type=str, default="data/fbank/vi_cuts_train_s1.jsonl.gz")
    parser.add_argument("--init-ckpt", type=str, default=C.INIT_CKPT)
    parser.add_argument("--bpe-model", type=str, default="data/lang_bpe_2000/bpe.model")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    add_model_arguments(parser)
    return parser


def load_batch(path: str, n: int, sp, device):
    cuts = []
    for c in load_manifest_lazy(path):
        if "_sp" in c.id:
            continue
        cuts.append(c)
        if len(cuts) == n:
            break
    feats = [torch.from_numpy(c.load_features()) for c in cuts]
    x = pad_sequence(feats, batch_first=True, padding_value=math.log(1e-10)).to(device)
    x_lens = torch.tensor([f.size(0) for f in feats], device=device)
    y = k2.RaggedTensor(sp.encode([c.supervisions[0].text for c in cuts]))
    return x, x_lens, y, cuts


def check(params, sp, device, x, x_lens, y) -> None:
    ds, kernel = params.tokenizer_downsample, params.tokenizer_downsample_kernel
    tag = f"ds{ds}-k{kernel}"
    model = get_model(params)
    ckpt = torch.load(params.init_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith("audio_tokenizer.")]
    # gipformer model.pt also ships a CTC head the transducer-only model does not use.
    bad_unexpected = [k for k in unexpected if not k.startswith("ctc_output.")]
    assert not bad and not bad_unexpected, (bad[:5], bad_unexpected[:5])
    assert missing, "expected audio_tokenizer.* to be missing from gipformer model.pt"
    model.to(device)
    model.train()
    apply_freeze_pretrained(model)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("audio_tokenizer.") for n in trainable), trainable[:5]

    tok = model.audio_tokenizer
    model.disable_audio_tokenizer = True
    enc, enc_lens = model.forward_encoder(x, x_lens)
    model.disable_audio_tokenizer = False
    emb, idx = tok(enc, enc_lens)
    t25 = enc.size(1)
    assert idx.size(1) == math.ceil(t25 / ds), (idx.shape, t25)
    assert emb.shape == enc.shape, (emb.shape, enc.shape)
    assert torch.equal(tok.token_lens(enc_lens), (enc_lens + ds - 1) // ds)
    _, lens_after = model.forward_encoder(x, x_lens)
    assert torch.equal(lens_after, enc_lens), "encoder_out_lens changed by the tokenizer"

    simple, pruned, _, _, _ = model(x=x, x_lens=x_lens, y=y, prune_range=5, am_scale=0.0, lm_scale=0.25)
    loss = 0.5 * simple + pruned
    assert torch.isfinite(loss), loss
    loss.backward()
    tok_grads = {n: p.grad for n, p in model.named_parameters() if n.startswith("audio_tokenizer.")}
    nonzero = [n for n, g in tok_grads.items() if g is not None and g.abs().sum() > 0]
    assert any("audio_tokenizer.down." in n for n in nonzero), "no gradient reaches the downsampler"
    assert any("audio_tokenizer.quantizer." in n for n in nonzero), "no gradient reaches the quantizer"
    frozen_with_grad = [n for n, p in model.named_parameters()
                        if not n.startswith("audio_tokenizer.") and p.grad is not None]
    assert not frozen_with_grad, frozen_with_grad[:5]

    n_tok = sum(p.numel() for p in tok.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    n_down = sum(p.numel() for p in tok.down.parameters())
    n_up = sum(p.numel() for p in tok.up.parameters())
    frames = int(x_lens.sum())
    print(
        f"smoke[{tag}]: ok  missing_keys={len(missing)} (all audio_tokenizer.*) "
        f"unexpected={len(unexpected)} (ctc_output.* only)  "
        f"T25={t25} tokens={idx.size(1)}  loss/frame={loss.item() / frames * 4:.3f}  "
        f"grads_nonzero={len(nonzero)}/{len(tok_grads)}  "
        f"params: model={n_all / 1e6:.2f}M tokenizer={n_tok / 1e6:.2f}M "
        f"(down={n_down / 1e6:.3f}M up={n_up / 1e6:.3f}M)",
        flush=True,
    )


def main():
    args = get_parser().parse_args()
    params = get_params()
    params.update(vars(args))
    params.use_audio_tokenizer = True
    params.causal = False
    params.freeze_pretrained = True
    sp = spm.SentencePieceProcessor()
    sp.load(params.bpe_model)
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()
    params.context_size = 2

    device = pick_device(params.device, params.min_free_gb)
    print(f"device: {device}", flush=True)
    x, x_lens, y, cuts = load_batch(params.cuts, params.num_cuts, sp, device)
    print(f"batch: {[c.id for c in cuts]} frames={x_lens.tolist()}", flush=True)
    torch.manual_seed(0)
    for k in [int(v) for v in params.kernels.split(",")]:
        params.tokenizer_downsample_kernel = k
        check(params, sp, device, x, x_lens, y)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("smoke: all passed", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
