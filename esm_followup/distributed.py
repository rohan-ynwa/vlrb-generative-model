"""Paired observed-prefix experiment. Run with two GPU hosts and one NCCL rank per host."""
import copy
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import EsmConfig, EsmModel, __version__

from context_study.data import FOLDS, DATA, digest, load, support, save_json
from context_study.prefix_check import known_prefix

PLAN = Path(__file__).with_name("prefix_plan.json")
P = json.loads(PLAN.read_text())
MODEL = Path("esm8")
OUT = Path("out")
B = P["global_batch"]
DEVICE = torch.device("cuda:0")


def encode(rows, fold):
    alphabet = (MODEL / "vocab.txt").read_text().splitlines()
    assert alphabet[:3] == ["<cls>", "<pad>", "<eos>"]
    with (DATA / f"voc.{fold}.tsv").open() as stream:
        tokens = list(csv.DictReader(stream, delimiter="\t"))
    seq = np.full((len(tokens), 24), -1, np.int64)
    for t in tokens:
        if t["slot_type"] == "LRRv":
            s = t["representative_aa"]
            assert len(s) == 24
            seq[int(t["token_id"])] = [alphabet.index(a) for a in s]
        if t["slot_type"] == "OOV":
            seq[int(t["token_id"])] = alphabet.index("X")
    assert (seq[np.unique(rows.x[:, 2:][rows.x[:, 2:] >= 0])] >= 0).all()
    return seq


class Inputs:
    def __init__(self, fold):
        self.rows, train, self.meta = load(fold)
        counts = Path("work/context_v1/counts")
        ref = json.loads((counts / "manifest.json").read_text())["folds"][fold]
        assert all(ref[key] == value for key,value in self.meta.items())
        assert digest(counts / (fold+".npz")) == ref["table_sha256"]
        self.features = encode(self.rows, fold)
        self.vocab = support(self.rows, train)
        self.keys = self.rows.keys(~train, train)
        with np.load(counts / (fold+".npz")) as expected:
            for key, val in self.keys.items():
                np.testing.assert_array_equal(val, expected[key])
        self.seen = known_prefix(self.rows, train, self.keys)
        rows, js = self.rows.targets(train).T
        self.by_j = {int(j): rows[js==j] for j in np.unique(js) if j>=2}
        self.js = np.array(list(self.by_j))
        n = np.array([len(v) for v in self.by_j.values()])
        self.freq = n / n.sum()
        self.size = int(self.rows.x[train].max())+1
        assert self.rows.x[:, :2].max() < self.size

    def schedule(self, steps):
        rng = np.random.default_rng(P["seed"])
        for _ in range(steps):
            j = int(rng.choice(self.js,p=self.freq))
            yield rng.choice(self.by_j[j],size=B,replace=True), j

    def batch(self, rows, j, full):
        x = self.rows.x[rows]
        # x[2] holds the first variable ID. x[j] is previous, x[j+1] is the label.
        ids = x[:, 2 if full else j : j+1]
        assert (ids >= 0).all()
        aa = self.features[ids].reshape(len(rows),-1)
        tokens = np.pad(aa, ((0,0),(1,1)), constant_values=(0,2))
        extra = np.column_stack((x[:,:2]+1,self.rows.k[rows],np.full(len(rows),j)))
        y = np.searchsorted(self.vocab,x[:,j+1])
        assert np.array_equal(self.vocab[y],x[:,j+1])
        return tuple(torch.as_tensor(a,device=DEVICE,dtype=torch.long) for a in (tokens,extra,y))


class Readout(nn.Module):
    def __init__(self, data, pretrained):
        super().__init__()
        cfg = EsmConfig.from_pretrained(MODEL,local_files_only=True)
        if pretrained:
            self.esm = EsmModel.from_pretrained(MODEL,local_files_only=True,
                                                 add_pooling_layer=False,use_safetensors=True)
        else:
            self.esm = EsmModel(cfg,add_pooling_layer=False)
        assert cfg.position_embedding_type == "rotary"
        self.esm.embeddings.position_embeddings.requires_grad_(False)
        self.esm.contact_head.requires_grad_(False)
        torch.manual_seed(P["seed"]+1)
        self.fixed = nn.Embedding(data.size+1,64)
        self.layout = nn.Embedding(11,32)
        self.readout = nn.Sequential(nn.LayerNorm(cfg.hidden_size),nn.Linear(cfg.hidden_size,256),nn.GELU())
        self.classifier = nn.Sequential(nn.Linear(448,256),nn.GELU(),nn.Linear(256,len(data.vocab)))

    def forward(self,tokens,extra):
        h = self.esm(input_ids=tokens).last_hidden_state[:, -25:-1].mean(1)
        x = torch.cat((self.readout(h),self.fixed(extra[:,:2]).flatten(1),
                       self.layout(extra[:,2:]).flatten(1)),dim=1)
        return self.classifier(x)


def optimizer(net):
    params=[p for p in net.esm.parameters() if p.requires_grad]
    head=[p for n,p in net.named_parameters() if not n.startswith("esm.")]
    return torch.optim.AdamW([{"params":params,"lr":P["encoder_lr"]},
                              {"params":head,"lr":P["head_lr"]}],weight_decay=P["weight_decay"])


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def rank_hashes(net):
    h=hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    values=[None]*2
    dist.all_gather_object(values,h.hexdigest())
    assert values[0]==values[1]
    return values


def step(net,opt,inp,amp=True):
    seq,extra,y=inp
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
        loss=nn.functional.cross_entropy(net(seq,extra),y)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def benchmark(d,rank):
    torch.manual_seed(P["seed"])
    net=Readout(d,True).to(DEVICE)
    ref=copy.deepcopy(net)
    wrapped=DDP(net,device_ids=[0],broadcast_buffers=False)
    # Test float32 gradient equivalence for a fixed 32-example batch.
    r=d.by_j[3][:32]
    step(wrapped,torch.optim.SGD(net.parameters(),lr=0.001),
         d.batch(np.split(r,2)[rank],3,True),False)
    step(ref,torch.optim.SGD(ref.parameters(),lr=0.001),d.batch(r,3,True),False)
    delta=max(float((a-b).detach().abs().max()) for a,b in zip(net.parameters(),ref.parameters()))
    assert delta < 1.e-5, delta
    hashes=rank_hashes(net)
    ref.load_state_dict(net.state_dict())
    perf={}
    for distributed in [False, True]:
        dist.barrier()
        if distributed or rank==0:
            n=wrapped if distributed else ref
            opt=optimizer(net if distributed else ref)
            torch.cuda.reset_peak_memory_stats()
            for i,(rows,j) in enumerate(d.schedule(36)):
                if i==6:
                    t=clock()
                if distributed:
                    rows=np.split(rows,2)[rank]
                step(n,opt,d.batch(rows,j,True))
            elapsed=clock()-t
            if distributed:
                elapsed_tensor=torch.tensor(elapsed,device=DEVICE)
                dist.all_reduce(elapsed_tensor,dist.ReduceOp.MAX)
                elapsed=elapsed_tensor.item()
            perf["two" if distributed else "one"]=dict(seconds=elapsed,targets_per_sec=30*B/elapsed)
        dist.barrier()
    if rank==0:
        perf.update(step_delta=delta,hashes=hashes,global_batch=B,steps_timed=30,
                    speedup=perf["one"]["seconds"]/perf["two"]["seconds"])
        print("benchmark",perf,flush=True)
        save_json(OUT/"benchmark.json",perf)
        upload(OUT/"benchmark.json")
    dist.barrier()


def upload(path):
    subprocess.run(["aws","s3","cp",str(path),os.environ["BASE"]+"/"+str(path),
                    "--only-show-errors"],timeout=180,check=True)


@torch.no_grad()
def evaluate(model,d,full,rank):
    model.eval()
    j=d.keys["j"]
    losses=torch.zeros(len(j),device=DEVICE)
    for pos in np.unique(j[j>=3]):
        idx=np.flatnonzero(j==pos)[rank::2]
        for start in range(0,len(idx),128):
            i=idx[start:start+128]
            x,ctx,y=d.batch(d.keys["row"][i],int(pos),full)
            losses[torch.as_tensor(i,device=DEVICE)]=nn.functional.cross_entropy(
                model(x,ctx),y,reduction="none")/math.log(2)
    dist.all_reduce(losses)
    v=losses.cpu().numpy().astype(float)
    assert np.isfinite(v).all() and (v[j<3]==0).all()
    return v


def fit(d,arm,rank,info):
    full=arm.endswith("_full")
    torch.manual_seed(P["seed"])
    net=Readout(d,arm.startswith("pre")).to(DEVICE)
    ddp=DDP(net,device_ids=[0],broadcast_buffers=False)
    opt=optimizer(net)
    w=net.esm.encoder.layer[-1].attention.self.value.weight
    start_w=w.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    start=clock()
    recent=[]
    for i,(rows,j) in enumerate(d.schedule(P["steps"]),1):
        loss=step(ddp,opt,d.batch(np.split(rows,2)[rank],j,full))
        if i==1 or i%128==0:
            dist.all_reduce(loss)
            recent.append([i,loss.item()/2/math.log(2),clock()-start])
            print(d.meta["fold"],arm,recent[-1],flush=True)
    duration=clock()-start
    hashes=rank_hashes(net)
    change=float((w.detach()-start_w).abs().max())
    assert change>0
    v=evaluate(net,d,full,rank)
    if rank==0:
        name=d.meta["fold"]+"-"+arm
        path=OUT/(name+".pt")
        torch.save({"weights":net.state_dict(),"classes":d.vocab.tolist(),"plan":P,
                    "source":d.meta,"arm":arm},path)
        info[arm]=dict(seconds=duration,history=recent,rank_hashes=hashes,
                       encoder_change=change,peak_bytes=torch.cuda.max_memory_allocated(),
                       checkpoint=digest(path))
        upload(path)
    dist.barrier()
    return v


def main():
    rank=int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"])==2 and digest(MODEL/"model.safetensors")==P["encoder_sha256"]
    torch.cuda.set_device(0)
    dist.init_process_group("nccl",timeout=timedelta(minutes=10))
    try:
        env=dict(host=platform.node(),device=torch.cuda.get_device_name(0),
                 torch=str(torch.__version__),transformers=__version__,cuda=torch.version.cuda,
                 nccl=torch.cuda.nccl.version(),rank=rank)
        nodes=[None,None]
        dist.all_gather_object(nodes,env)
        assert nodes[0]["host"]!=nodes[1]["host"]
        print("nodes",nodes,flush=True)
        OUT.mkdir(exist_ok=True)
        summary={}
        for index,fold in enumerate(FOLDS):
            d=Inputs(fold)
            if not index:
                benchmark(d,rank)
            info=dict(source=d.meta,plan=P,code=digest(__file__),nodes=nodes)
            scores={a:fit(d,a,rank,info) for a in P["arms"]}
            if rank==0:
                path=OUT/(fold+".npz")
                np.savez_compressed(path,**scores,**d.keys,seen=d.seen)
                info["table"]=digest(path)
                upload(path)
                save_json(OUT/(fold+".json"),info)
                upload(OUT/(fold+".json"))
                summary[fold]=info["table"]
                print("SAVED",fold,flush=True)
            dist.barrier()
        if rank==0:
            save_json(OUT/"complete.json",summary)
            upload(OUT/"complete.json")
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
