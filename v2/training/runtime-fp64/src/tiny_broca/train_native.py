"""Train the format5 native-mel predictor locally with its decoder frozen.

This is supervised text/duration/prosody/native100 training, without waveform
GAN updates. Recorded prosody conditions the harmonic mel target. Validation
also reports predicted-prosody mismatch. Neither score certifies audio quality.
Use a new output directory for a new recipe; --resume restores exact state.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import BucketSampler
from .journal import atomic_json, file_hash
from .losses import masked_mean
from .native_data import NativeDataset, atomic_torch, collate_native
from .neural_tts import load_native_state
from .train import check_leakage, masked_std


def objective(model, batch, teacher_probability=1.):
    """The corrected pilot loss, using native100 rather than auxiliary mel80."""
    h, token_mask = model.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
    duration_output = model.duration(h, token_mask)
    present = batch["durations"] > 0
    pausable = token_mask & ~model.phone_tokens[batch["tokens"]]
    duration = masked_mean((duration_output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
    pause = masked_mean(F.binary_cross_entropy_with_logits(duration_output[..., 1], present.float(), reduction="none"), pausable)
    frames, frame_mask, lengths = model.expand(h, batch["durations"], token_mask, batch["speakers"])
    if not torch.equal(lengths, batch["frame_lengths"]):
        raise ValueError("durations do not cover the native target frames")
    hidden, prediction = model.predict_prosody(frames, frame_mask)
    target, trusted = batch["prosody"], batch["pitch_trusted"]
    pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + .1 * (1 - trusted)))
    voiced = frame_mask * target[..., 1] * trusted
    enough = (voiced.sum(1) >= 10).float()
    spread = masked_mean((masked_std(prediction[..., 0], voiced) - masked_std(target[..., 0], voiced)).abs(), enough)
    voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
    energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
    if not 0 <= teacher_probability <= 1:
        raise ValueError("teacher_probability must be between zero and one")
    if teacher_probability == 1:
        condition = target
    elif teacher_probability == 0:
        condition = model.hard_prosody(prediction.detach())
    else:
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, model.hard_prosody(prediction.detach()))
    mel = model.conditioned_mel(model.decode(hidden, condition, frame_mask), condition)
    expected = batch["native_mel"]
    if mel.shape != expected.shape:
        raise ValueError("expected directly extracted native100 targets")
    mel_loss = masked_mean((mel - expected).abs().mean(-1), frame_mask)
    delta = masked_mean(((mel[:, 1:] - mel[:, :-1]) - (expected[:, 1:] - expected[:, :-1])).abs().mean(-1),
                        frame_mask[:, 1:] & frame_mask[:, :-1])
    loss = duration + pause + 2*pitch + 2*spread + voicing + energy + 2*mel_loss + .2*delta
    with torch.no_grad():
        predicted_length = model.predict_durations(h, token_mask, batch["tokens"]).sum(1)
        ratio = (predicted_length / lengths).mean()
        error = ((predicted_length - lengths).abs() / lengths).mean()
    return loss, dict(duration=duration, pause=pause, pitch=pitch, spread=spread,
                      voicing=voicing, energy=energy, mel=mel_loss, delta=delta,
                      duration_ratio=ratio, duration_error=error)


@torch.inference_mode()
def validate(model, dataset, device, batch_size):
    model.eval()
    result = {}
    for label, probability in (("recorded_prosody", 1.), ("predicted_prosody", 0.)):
        totals = {}
        for start in range(0, len(dataset), batch_size):
            indices = list(range(start, min(start + batch_size, len(dataset))))
            batch = collate_native([dataset[i] for i in indices], device)
            _, metrics = objective(model, batch, probability)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.) + float(value) * len(indices)
        result[label] = {k: v / len(dataset) for k, v in totals.items()}
    return result


def restore_optimizer(optimizer, state, device):
    optimizer.load_state_dict(state)
    for group in optimizer.state.values():
        for key, value in group.items():
            if isinstance(value, torch.Tensor):
                group[key] = value.cpu() if key == "step" else value.to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-from", type=Path, help="Format5 model; new optimizer, sampler and step zero, same voice identities")
    source.add_argument("--resume", action="store_true", help="Continue output/last.pt with the exact recipe and RNG state")
    parser.add_argument("--steps", type=int, default=2000, help="Total optimizer steps for this run")
    parser.add_argument("--max-seconds", type=float, default=3600, help="Stop and checkpoint at a step boundary after this wall time")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--half-life", type=int, default=2000)
    parser.add_argument("--frame-budget", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if min(args.steps, args.max_seconds, args.lr, args.warmup, args.half_life,
           args.frame_budget, args.batch_size, args.validate_every, args.log_every) <= 0 or not all(math.isfinite(x) for x in (args.lr, args.max_seconds)):
        parser.error("training limits and schedule values must be positive and finite")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


def train(args):
    if not args.resume and any(p.name != "training.lock" for p in args.output.iterdir()):
        raise FileExistsError("output is not empty; use a new run directory or --resume")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    checkpoint = args.output / "last.pt" if args.resume else args.init_from
    source_hash = file_hash(checkpoint)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = load_native_state(state)
    model.vocoder.requires_grad_(False)
    datasets = {s:NativeDataset(args.annotations / (s + ".jsonl"), model.config, args.targets)
                for s in ("train", "validation")}
    check_leakage(datasets["train"], datasets["validation"])
    for dataset in datasets.values():
        dataset.preload()
    training_state = state.get("training")
    if args.resume and training_state is None:
        raise ValueError("--resume requires a native training checkpoint")
    recipe = {"version":1, "objective":"corrected-native100-harmonic-pilot",
              "init_sha256":training_state["recipe"]["init_sha256"] if args.resume else source_hash,
              "annotations":{s:d.fingerprint for s,d in datasets.items()},
              "target_metadata_sha256":file_hash(args.targets / "targets.json"),
              "config":json.loads(json.dumps(model.config.to_dict())), "torch_version":str(torch.__version__),
              "device":args.device, "num_threads":4, "seed":args.seed,
              "lr":args.lr, "warmup":args.warmup, "half_life":args.half_life,
              "frame_budget":args.frame_budget, "batch_size":args.batch_size,
              "validate_every":args.validate_every, "teacher_probability":1.,
              "condition_selection":"deterministic at probability0/1; validation does not consume training RNG",
              "frozen_decoder":True, "native_log_floor":1e-7, "harmonic_strength":.5,
              "loss_weights":{"duration":1, "pause":1, "pitch":2, "spread":2,
                              "voicing":1, "energy":1, "mel":2, "delta":.2},
              "code_sha256":{name:file_hash(Path(__file__).with_name(name)) for name in
                             ("train_native.py", "native_data.py", "neural_tts.py", "neural_vocoder.py", "model.py", "data.py", "text.py")}}
    if args.resume:
        if training_state["recipe"] != recipe or json.loads((args.output / "recipe.json").read_text()) != recipe:
            raise ValueError("resume recipe/data/code changed; start a new run with --init-from")
    else:
        atomic_json(args.output / "recipe.json", recipe)
    model.to(args.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(.9, .98), weight_decay=.01)
    sampler = BucketSampler(datasets["train"].lengths, args.frame_budget, args.batch_size, args.seed)
    step, best = 0, float("inf")
    if args.resume:
        restore_optimizer(optimizer, training_state["optimizer"], args.device)
        sampler.load_state(training_state["sampler"])
        torch.set_rng_state(training_state["torch_rng"])
        if args.device == "mps":
            torch.mps.set_rng_state(training_state["device_rng"])
        elif args.device == "cuda":
            torch.cuda.set_rng_state(training_state["device_rng"])
        step, best = state["step"], training_state["best_teacher_mel"]
    if step >= args.steps:
        raise ValueError("checkpoint already reached the requested total steps")
    started, window = time.monotonic(), []
    print(json.dumps({"trainable_parameters":sum(p.numel() for p in parameters),
                      "frozen_decoder_parameters":sum(p.numel() for p in model.vocoder.parameters()),
                      "train_clips":len(datasets["train"]), "validation_clips":len(datasets["validation"]),
                      "start_step":step}), flush=True)
    while step < args.steps:
        model.train()
        model.vocoder.eval()
        batch = collate_native([datasets["train"][i] for i in sampler.next()], args.device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = objective(model, batch, 1.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1, (step + 1) / args.warmup) * 2**(-step / args.half_life)
        optimizer.step()
        step += 1
        window.append(float(loss.detach()))
        stop = step == args.steps or time.monotonic() - started >= args.max_seconds
        needs_validation = step % args.validate_every == 0 or stop
        record = {"step":step, "seconds":time.monotonic() - started}
        if needs_validation:
            values = validate(model, datasets["validation"], args.device, args.batch_size)
            record["validation"] = values
            score = values["recorded_prosody"]["mel"]
            improved, best = score < best, min(score, best)
            snapshot = {k:v for k,v in state.items() if k not in ("model", "training")}
            snapshot.update(step=step, model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            status="development native-mel training; decoder frozen; listening approval pending")
            snapshot["provenance"] = {**state.get("provenance", {}), "native_training_recipe":recipe}
            device_rng = (torch.mps.get_rng_state() if args.device == "mps" else
                          torch.cuda.get_rng_state() if args.device == "cuda" else None)
            snapshot["training"] = {"recipe":recipe, "optimizer":optimizer.state_dict(),
                                    "sampler":sampler.state(), "torch_rng":torch.get_rng_state(),
                                    "device_rng":device_rng, "best_teacher_mel":best}
            atomic_torch(args.output / "last.pt", snapshot)
            if improved:
                atomic_torch(args.output / "best.pt", snapshot)
                inference = {k:v for k,v in snapshot.items() if k != "training"}
                atomic_torch(args.output / "model-best.pt", inference)
        if step % args.log_every == 0 or needs_validation:
            record.update(loss=sum(window)/len(window), metrics={k:float(v.detach()) for k,v in metrics.items()})
            window = []
            print(json.dumps(record, allow_nan=False), flush=True)
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        if stop:
            break


if __name__ == "__main__":
    main()
