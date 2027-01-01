"""E001: frozen Gaussian actor gradient reliability (fixed reset, gamma=1).

python -m tools.e001 --ppo-run runs/my-run --checkpoint latest --sigma learned --output runs/e001
python -m tools.e001 --imitation p64_4_0.npy --output runs/e001-bc
python -m tools.e001 --untrained --output runs/e001-init

No optimizer steps. MC uses final score minus independent pilot mean (equivalent
to return-to-go with baseline pilot mean minus current accumulated score).
GAE uses the saved critic on the same complete episodes. Smaller budgets are
nested prefixes, with terminal tail available. These are raw actor gradients,
not full SB3 PPO updates. Paired tests use fresh common random numbers.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from agents.common.observation import ObservationConfig, canonical_observation
from agents.common.outcome import LapTracker, TaskConfig
from agents.common.reward import race_score
from agents.common.run import make_env, git_value
from tools.compare_controllers import load_snapshot


def setup(args):
    from gymnasium.spaces import Box
    from stable_baselines3.common.policies import ActorCriticPolicy
    torch.manual_seed(args.seed)
    task, obs = TaskConfig(), ObservationConfig()
    info = {}
    if args.ppo_run:
        from stable_baselines3 import PPO
        cfg = json.loads((args.ppo_run / "config.json").read_text())
        task, obs = TaskConfig(**cfg["task"]), ObservationConfig(**cfg["observation"])
        if cfg["algorithm"] != "SB3 PPO" or cfg["hyperparams"]["gamma"] != 1:
            raise ValueError("Expected undiscounted SB3 PPO")
        model, info = load_snapshot(args.ppo_run, args.checkpoint, "ppo", PPO)
        pol = model.policy
        if model.use_sde or pol.squash_output or model.gamma != 1:
            raise ValueError("Expected ordinary unsquashed Gaussian PPO with gamma=1")
        info["gae_lambda"] = model.gae_lambda
    else:
        pol = ActorCriticPolicy(Box(-np.inf, np.inf, (obs.size,)), Box(-1., 1., (2,)),
                                lambda _: 0.0003, net_arch=dict(pi=[64,64], vf=[64,64]))
    pol.eval()
    actor = nn.Sequential(pol.mlp_extractor.policy_net, pol.action_net)
    if args.imitation:
        p = np.load(args.imitation, allow_pickle=False).astype("f")
        if p.shape != (5698,) or not np.isfinite(p).all():
            raise ValueError("Expected 5698 finite imitation parameters")
        info["weight_sha256"] = hashlib.sha256(args.imitation.read_bytes()).hexdigest()
        blocks = np.split(p, np.cumsum([1344,64,4096,64,128]))
        with torch.no_grad():
            for t, x in zip(actor.parameters(), blocks):
                t.copy_(torch.from_numpy(x.reshape(tuple(reversed(t.shape))).T))
    info.update(task=vars(task), observation=vars(obs))
    return actor, pol, task, obs, info


@torch.no_grad()
def episode(env, task, obs, actor, sigma, rng):
    state, info = env.reset(seed=0)
    tracker = LapTracker(env.track_view(), state, info, config=task)
    rows, prev = [], 0.
    while not tracker.done:
        x = canonical_observation(env.track_view(), state, obs)
        z = rng.normal(size=2)
        raw = actor(torch.from_numpy(x)).numpy() + sigma*z
        state, _, term, cut, info = env.step(np.clip(raw, -1, 1).astype("f"))
        out = tracker.update(state, info, term, cut)
        score = race_score(out, task)
        rows.append((x, z, score-prev, np.abs(raw) >= 1))
        prev = score
    return rows, score, out.metrics()["best_lap_time"]


def estimate(actor, pol, episodes, sigma, baseline, lam, sizes):
    x, z, rewards, sat = map(np.asarray, zip(*(r for ep, _, _ in episodes for r in ep)))
    x = torch.as_tensor(x)
    weights = {"mc": np.concatenate([np.full(len(ep), s-baseline) for ep,s,_ in episodes])}
    if lam is not None:
        values = pol.predict_values(x).detach().numpy().ravel()
        adv = np.empty(len(x))
        start = 0
        for ep, _, _ in episodes:
            nxt = acc = 0.
            for i in reversed(range(start, start+len(ep))):
                acc = rewards[i]+nxt-values[i]+lam*acc
                adv[i], nxt = acc, values[i]
            start += len(ep)
        weights["gae"] = adv
    result = {}
    for method, w in weights.items():
        for n in sizes:
            # Gaussian log-probability derivative at the frozen sampling policy.
            coef = torch.as_tensor(z[:n]/sigma*w[:n,None], dtype=x.dtype)
            grad = torch.autograd.grad((actor(x[:n])*coef).sum()/n, tuple(actor.parameters()))
            result[method,n] = parameters_to_vector(grad).double().numpy()
    return result, sat


def summarize(G, ref):
    norms = np.linalg.norm(G,axis=1)
    unit = G[norms>0]/norms[norms>0,None]
    pair = (unit@unit.T)[np.triu_indices(len(unit),1)]
    var = np.var(G,axis=0,ddof=1).sum()
    signal = np.sum(G.mean(0)**2)-var/len(G)
    return dict(mean_cos=pair.mean() if pair.size else None,
                negative_fraction=(pair<0).mean() if pair.size else None,
                reference_cos=(unit@ref).mean()/np.linalg.norm(ref)
                if len(unit) and np.linalg.norm(ref) else None,
                zero_count=int(sum(norms==0)), median_norm=np.median(norms),
                snr_squared_unclamped=signal/var if var else None)


def sensitivity(actor, rows):
    """Top 50 right singular vectors of mean-action Jacobian on nominal lap."""
    idx = np.linspace(0,len(rows)-1,min(len(rows),188),dtype=int)
    x = torch.as_tensor(np.stack([rows[i][0] for i in idx]))
    J = torch.stack([parameters_to_vector(torch.autograd.grad(
        y,tuple(actor.parameters()),retain_graph=True)) for y in actor(x).flatten()]).double()
    val,U = torch.linalg.eigh(J@J.T)
    take = val[-50:] > val[-1]*1e-12
    return ((U[:,-50:][:,take].T@J)/val[-50:][take,None].sqrt()).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--ppo-run", type=Path)
    group.add_argument("--imitation", type=Path)
    group.add_argument("--untrained", action="store_true")
    p.add_argument("--checkpoint", default="latest")
    p.add_argument("--sigma", nargs="+", default=["0.01","0.05"])
    p.add_argument("--sizes", nargs="+", type=int, default=[1024,4096,16384])
    p.add_argument("--replicates", type=int, default=20)
    p.add_argument("--pilot", type=int, default=8)
    p.add_argument("--reference", type=int, default=4, help="independent max-size batches")
    p.add_argument("--pairs", type=int, default=4, help="fresh noisy episodes per direction")
    p.add_argument("--alpha", type=float, default=1e-4, help="relative actor L2 step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.sizes+[args.pilot,args.reference,args.pairs])<1 or args.replicates<2 or args.seed<0 or not 0<args.alpha<1:
        p.error("invalid sample counts, seed or relative step")
    if "learned" in args.sigma and not args.ppo_run:
        p.error("learned sigma requires --ppo-run")
    torch.set_num_threads(1)
    actor, pol, task, obs, meta = setup(args)
    theta = parameters_to_vector(actor.parameters()).detach().clone()
    sigmas = [pol.log_std.detach().double().exp().numpy() if s=="learned"
              else np.full(2,float(s)) for s in args.sigma]
    if not np.all(np.isfinite(sigmas)) or np.min(sigmas)<=0:
        p.error("sigma must be finite and positive")
    env = make_env(task)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    def roll(sig, *key):
        return episode(env,task,obs,actor,sig,np.random.default_rng([args.seed,*key]))
    rows, initial, lap = roll(0.,0)
    basis = sensitivity(actor, rows)
    meta["basis_rank"] = len(basis)
    meta.update(args=vars(args), commit=git_value("rev-parse","HEAD"), initial_score=initial,
                initial_lap=lap, sigmas=np.array(sigmas).tolist(), torch=torch.__version__)
    (out/"config.json").write_text(json.dumps(meta,indent=2,default=str))
    def record(file, row):
        path = out/(file+".csv")
        with path.open("a",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(row))
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
    for si,sig in enumerate(sigmas):
        base = np.mean([roll(sig,si,1,j)[1] for j in range(args.pilot)])
        batches = []
        for j in range(args.replicates+args.reference):
            eps, count = [], 0
            while count < max(args.sizes):
                ep = roll(sig,si,2,j,len(eps))
                count += len(ep[0])
                eps.append(ep)
            grads,sat = estimate(actor,pol,eps,sig,base,meta.get("gae_lambda"),args.sizes)
            batches.append(grads)
            record("batches",dict(condition=si,batch=j,reference=j>=args.replicates,
                   steps=count,episodes=len(eps),finishes=sum(e[2] is not None for e in eps),
                   baseline=base,drive_sat=sat[:,0].mean(),steer_sat=sat[:,1].mean()))
            print(si,j,count,flush=True)
        for method,n in batches[0]:
            G = np.stack([b[method,n] for b in batches])
            np.save(out/f"grad_{si}_{method}_{n}.npy",G)
            ref = np.mean([b[method,max(args.sizes)] for b in batches[args.replicates:]],0)
            tag = dict(condition=si,method=method,steps=n)
            g = G[:args.replicates]
            energy = np.sum(g*g)
            r50 = np.sum((g@basis.T)**2)/energy if energy else None
            record("summary",dict(**tag,r50=r50,**summarize(g,ref)))
            for j,v in enumerate(G[:args.replicates]):
                norm = np.linalg.norm(v)
                if not norm:
                    continue
                delta = torch.as_tensor(v/norm,dtype=theta.dtype)*args.alpha*theta.norm()
                for sign in [1,-1]:
                    vector_to_parameters(theta+sign*delta,actor.parameters())
                    _,score,lap = roll(0.,0)
                    for k in range(args.pairs):
                        _,reward,t = roll(sig,si,3,j,k)
                        record("paired",dict(**tag,batch=j,sign=sign,pair=k,score=reward,
                               lap=t,det_score=score,det_lap=lap))
                vector_to_parameters(theta.clone(),actor.parameters())
    env.close()


if __name__=="__main__":
    main()
