"""MoTac-VLA single-task distributed training, one complete policy per H100."""
from datetime import timedelta
import fcntl
import json
import math
import os
import shutil
import time

import settings as s
from preflight import MICRO, recipe


def isolate_rank():
    """Restrict visibility before importing PyTorch or loading the model."""
    rank = int(os.environ["LOCAL_RANK"])
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if (int(os.environ["WORLD_SIZE"]) != s.WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != s.WORLD
            or rank != int(os.environ["RANK"]) or not 0 <= rank < s.WORLD
            or len(devices) != s.WORLD or len(set(devices)) != s.WORLD):
        raise RuntimeError("require eight distinct local H100 ranks launched via train.sh")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    return rank


if __name__ == "__main__":
    LOCAL_RANK = isolate_rank()

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data import PolicyData, RATES, load_split, save, cache_plan
from sampler import batch_indices


def lr_factor(step):
    if not 1 <= step <= s.STEPS:
        raise ValueError(step)
    if step <= 500:
        return step / 500
    return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 500) / (s.SCHEDULE - 500)))


def validation_due(step):
    return step in (50, 100, 250) or (step > 0 and step % 500 == 0)


def summarize(totals, expected, fixed):
    n, loss, arm, grip = totals.tolist()
    if n <= 0 or n != expected or not torch.isfinite(totals).all():
        raise RuntimeError("incomplete or nonfinite validation")
    return dict(n=int(n), val_action_l1=loss/n, arm_mrad=arm/n,
                grip_mm=None if fixed else grip/n,
                first_step_l1=arm/n if fixed else (7*arm + 10*grip)/(8*n))


@torch.no_grad()
def evaluate(net, val, rank):
    """Each held-out time anchor contributes once, including incomplete final batches."""
    from feedback import objective
    net.eval()
    sums = torch.zeros(4, device="cuda", dtype=torch.float64)
    for ix in torch.arange(rank, len(val.rgb), s.WORLD).split(MICRO):
        rgb, q, y, mask, t = val.batch(ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(rgb, q, t)
        delta = (pred[:, 0].float() - y[:, 0]).abs()
        arm = delta[:, :7].mean(1) * 50
        grip = torch.zeros_like(arm) if s.FIXED else delta[:, 7] * 39
        per_sample = objective(pred, y, mask, reduction="none")
        sums += torch.stack((torch.ones_like(arm), per_sample, arm, grip), 1).double().sum(0)
    dist.all_reduce(sums)
    net.train()
    return summarize(sums, len(val.rgb), s.FIXED)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def manifest(counts):
    from backbone import CHECKSUM
    from data import paths
    rgb_dir, touch_dir = paths(s.TASK)
    return dict(**recipe(s.TASK), source=s.source_id(), base=CHECKSUM, revision=s.REVISION,
                rgb=s.digest(rgb_dir / "ready.json"), touch=s.digest(touch_dir / "ready.json"),
                lr=RATES, parameters=counts,
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                sample_seed=s.SAMPLE_SEED, augmentation_seed=s.AUGMENT_SEED,
                history=s.HISTORY, horizon=s.HORIZON, rate=s.RATE, fixed_aperture=s.FIXED,
                loss="masked action L1", optimizer="AdamW", weight_decay=0.01,
                selection="minimum validation first_step_l1")


def restore_metrics(path, state):
    """Preserve interrupted records separately and resume at the committed log offset."""
    if not path.exists() and not state:
        return
    raw = path.read_bytes()
    n = state["metrics_bytes"] if state else 0
    if state and (not 0 < n <= len(raw) or raw[n-1:n] != b"\n"
                  or json.loads(raw[:n].splitlines()[-1])["step"] != state["step"]):
        raise RuntimeError("metric log does not match rolling.pt")
    if len(raw) > n:
        path.with_name(f"interrupted-{time.time_ns()}.jsonl").write_bytes(raw[n:])
        with path.open("r+b") as stream:
            stream.truncate(n)


def resume(out, meta):
    if (out / "completed.json").exists():
        raise RuntimeError("refusing to modify a sealed run")
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != meta:
        raise RuntimeError("run metadata changed, choose a different output root")
    rolling = out / "rolling.pt"
    if not rolling.exists():
        if (out / "best.pt").exists():
            raise RuntimeError("existing policy lacks optimizer state")
        return None
    state = torch.load(rolling, map_location="cpu", weights_only=True, mmap=True)
    k = state["step"]
    if (not manifest_path.exists() or state["manifest"] != meta or type(k) is not int
            or not 0 < k <= s.STEPS or not validation_due(k)
            or not 0 < state["best_step"] <= k or not math.isfinite(state["best"])
            or len(state["rng"]) != s.WORLD or not state["optimizer"]["state"]
            or (state["best_step"] < k and not (out / "best.pt").is_file())):
        raise RuntimeError("missing or incompatible training snapshot")
    return state


def publish(out, state):
    """Commit pure state tensors separately, after the corresponding training snapshot."""
    if state["best_step"] == state["step"]:
        weights = {name: param.detach().cpu() for name, param in state["model"].items()}
        save(weights, out / "best.pt")


def save_progress(out, net, opt, rank, step, scores, meta, best, best_step):
    gpu_state = torch.cuda.get_rng_state().cuda()
    rng = [torch.empty_like(gpu_state) for _ in range(s.WORLD)]
    dist.all_gather(rng, gpu_state)
    if rank == 0:
        if shutil.disk_usage(out).free < 6 * 2**30:
            raise RuntimeError("insufficient free space for the next checkpoint")
        state = dict(step=step, manifest=meta, model=net.state_dict(), optimizer=opt.state_dict(),
                     validation=scores, rng=[r.cpu() for r in rng], best=best, best_step=best_step,
                     metrics_bytes=(out / "metrics.jsonl").stat().st_size)
        save(state, out / "rolling.pt")
        publish(out, state)
    dist.barrier()


def train(out, rank):
    from feedback import audit_feedback, create, objective
    from model import audit_grads, block

    log_path = out / "metrics.jsonl"

    def log(event, **fields):
        if rank == 0:
            line = json.dumps(dict(utc=time.strftime("%FT%TZ", time.gmtime()), event=event,
                                   **fields), allow_nan=False)
            with log_path.open("a") as stream:
                stream.write(line + "\n")
            print(line, flush=True)

    torch.manual_seed(s.SEED)
    torch.set_float32_matmul_precision("high")
    tr, va, cache = load_split()
    fit_train, fit_val = cache_plan(tr, va, torch.cuda.mem_get_info()[0])
    dataset = PolicyData(tr, rank, cache, resident=fit_train)
    val = PolicyData(va, rank, cache, validation=True, resident=fit_val)
    n = len(dataset.rgb)
    if n < s.GLOBAL or n != sum(e["n"] for e in tr) or len(val.rgb) != sum(e["n"] for e in va):
        raise RuntimeError("invalid training or validation length")
    net = create().cuda()
    groups = {k: [] for k in RATES}
    for key, p in net.named_parameters():
        if not p.requires_grad:
            raise RuntimeError(f"expected full fine-tuning, frozen parameter {key}")
        groups[block(key)].append(p)
    counts = {k: sum(p.numel() for p in params) for k, params in groups.items()}
    if min(counts.values()) < 1:
        raise RuntimeError("an optimizer group is empty")
    meta = manifest(counts)
    state = resume(out, meta)
    if state:
        net.load_state_dict(state["model"], strict=True)
    ddp = DDP(net, device_ids=[0], broadcast_buffers=False, bucket_cap_mb=32,
              gradient_as_bucket_view=True)
    opt = torch.optim.AdamW([dict(params=params, lr=RATES[k], name=k)
                             for k, params in groups.items()], fused=True, weight_decay=0.01)
    if rank == 0:
        write_json(out / "manifest.json", meta)
        restore_metrics(log_path, state)
        if state:
            publish(out, state)
    start, best, best_step = 0, math.inf, 0
    torch.manual_seed(s.AUGMENT_SEED + rank)
    if state:
        start, best, best_step = state["step"], state["best"], state["best_step"]
        opt.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"][rank])
        del state
    dist.barrier()
    if start < s.STEPS:
        log("start", step=start, rank_batch=MICRO, samples=n, validation_samples=len(val.rgb),
            train_cache_gpu=fit_train, validation_cache_gpu=fit_val, parameters=sum(counts.values()))
    torch.cuda.reset_peak_memory_stats()
    running = torch.zeros((), device="cuda")
    last, since = start, time.monotonic()
    for step in range(start+1, s.STEPS+1):
        for group in opt.param_groups:
            group["lr"] = lr_factor(step) * RATES[group["name"]]
        opt.zero_grad(set_to_none=True)
        ix = batch_indices(step - 1, n)[rank]
        rgb, q, target, mask, t = dataset.batch(ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(ddp(rgb, q, t), target, mask)
        loss.backward()
        if step == start + 1:
            norms = audit_grads(net)
            head = net.net.action_head
            feedback_norms = audit_feedback(head)
            probes = {k: max(group, key=lambda p: p.numel()) for k, group in groups.items()}
            probes.update(contact=head.contact[0].weight, change=head.change[0].weight,
                          motion=head.motion[0].weight, gate=head.gate.weight,
                          read=head.read.in_proj_weight, queries=head.queries)
            before = {k: p.detach().clone() for k, p in probes.items()}
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, foreach=True, error_if_nonfinite=True
        )
        opt.step()
        if step == start + 1:
            updates = {k: (p.detach() - before[k]).abs().max().item() for k, p in probes.items()}
            if not all(math.isfinite(v) and v > 0 for v in updates.values()):
                raise RuntimeError(f"parameter update check failed: {updates}")
            log("gradient_check", step=step, norms=norms, feedback_norms=feedback_norms, updates=updates)
            del before, probes
        running += loss.detach()
        due = validation_due(step)
        if due or step % 50 == 0 or step - start in (1, 10, 25):
            dist.all_reduce(running)
            average = running.item() / (s.WORLD * (step-last))
            if not math.isfinite(average):
                raise FloatingPointError("nonfinite training loss")
            elapsed = time.monotonic() - since
            log("train", step=step, loss=average, grad_norm=norm.item(),
                seconds_per_step=elapsed/(step-last), samples_per_second=s.GLOBAL*(step-last)/elapsed,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
            running.zero_()
            last = step
            if due:
                scores = evaluate(net, val, rank)
                if scores["first_step_l1"] < best:
                    best, best_step = scores["first_step_l1"], step
                log("validation", step=step, best_step=best_step, **scores)
                save_progress(out, net, opt, rank, step, scores, meta, best, best_step)
            since = time.monotonic()

    # Each rank reopens the exact tensor file that a downstream consumer will see.
    weights = torch.load(out / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(weights, strict=True)
    checked = evaluate(net, val, rank)
    if not math.isclose(checked["first_step_l1"], best, rel_tol=1e-5, abs_tol=1e-5):
        raise RuntimeError("reloaded policy validation differs from the selection score")
    if rank == 0:
        log("complete", step=s.STEPS, best_step=best_step, **checked)
        write_json(out / "completed.json", dict(
            task=s.TASK, best_step=best_step, validation=checked, sha256=s.digest(out/"best.pt")
        ))
    dist.barrier()


def main(rank):
    if (not __debug__ or torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0)
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("each rank must own a single BF16-capable H100")
    torch.cuda.set_device(0)
    out = s.RUN_ROOT / s.TASK
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        lock = (out / ".writer.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.init_process_group("nccl", timeout=timedelta(seconds=1200), device_id=torch.device("cuda", 0))
    try:
        train(out, rank)
    finally:
        dist.destroy_process_group()
        if rank == 0:
            lock.close()


if __name__ == "__main__":
    main(LOCAL_RANK)
