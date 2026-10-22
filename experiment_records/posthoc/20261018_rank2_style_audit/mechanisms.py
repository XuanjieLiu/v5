"""No optimizer steps on models: gradient conflict and BN calibration probes."""
import os
import torch
import torch.nn.functional as F

from audit import (RUN_A, RUN_B, PAGES, SEED, balanced_pages, color_report,
                   dump, encode, decode, bn_batch_mode, load_yaml, FrozenV3)
from src.train import build_v3_loss
from src.pipelines.common import forward_v3_page, encode_with_vq_ste
from src.data import enumerate_int_triplets


def grouped_gradients(loss, model):
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    gradients = torch.autograd.grad(loss, [p for _,p in named], allow_unused=True)
    groups = {}
    for group in ("encoder.", "encoder.linear_s.", "decoder.", "decoder.linear_s."):
        groups[group] = torch.cat([
            (torch.zeros_like(p) if g is None else g).detach().flatten().cpu()
            for (n,p),g in zip(named,gradients) if n.startswith(group)])
    return groups


def gradient_probe(v3, source, ood, state):
    loss_fn = build_v3_loss(v3)
    triplets = torch.tensor(enumerate_int_triplets(0,15),device="cuda")
    records = []
    for repeat in range(4):
        v3.model.load_state_dict(state)
        for n,p in v3.model.named_parameters():
            p.requires_grad_(not n.startswith("vq."))
        v3.model.train()
        source_ix = (torch.arange(8)[:,None]*PAGES + torch.arange(repeat*4, repeat*4+4)).flatten()
        sf = forward_v3_page(v3,source["images"][source_ix].cuda(),loss_fn,freeze_codebook=True)
        source_loss = 30*sf.losses["total_loss"]
        gs = grouped_gradients(source_loss,v3.model)
        source_value = source_loss.item()
        del sf,source_loss
        v3.model.eval()
        images = ood["images"][torch.arange(8)*PAGES+repeat].cuda()
        _,style,q,_ = encode_with_vq_ste(v3,images,freeze_codebook=True)
        generator = torch.Generator(device="cuda").manual_seed(SEED+repeat)
        positions = triplets[torch.randint(len(triplets),(8,8),device="cuda",generator=generator)]
        page_ix = torch.arange(8,device="cuda")[:,None,None]
        pred = v3.reconstruct(q[page_ix,positions].reshape(-1,3,512),
                              style[page_ix,positions].reshape(-1,3,512))
        target = images[page_ix,positions].reshape(-1,3,*images.shape[-3:])
        loss = 3*F.mse_loss(pred,target)
        go = grouped_gradients(loss,v3.model)
        result = {"source_loss_weighted":source_value,"triplet_recon_weighted":loss.item(),"groups":{}}
        for name in gs:
            a,b = gs[name],go[name]
            result["groups"][name] = {
                "source_norm":a.norm().item(),"ood_recon_norm":b.norm().item(),
                "source_over_ood":(a.norm()/b.norm().clamp_min(1e-12)).item(),
                "cosine":F.cosine_similarity(a,b,dim=0).item(),
            }
        records.append(result)
        del gs,go,pred,loss,q,style
    v3.model.load_state_dict(state)
    v3.model.eval()
    for p in v3.model.parameters():
        p.requires_grad_(False)
    return records


@torch.no_grad()
def recalibrate(v3, source, adapt, seen, ood, state, encoder_too=False):
    v3.model.load_state_dict(state)
    v3.model.eval()
    modules = [v3.model.decoder]
    if encoder_too:
        modules.append(v3.model.encoder)
    momenta = {}
    for module in modules:
        for sub in module.modules():
            if isinstance(sub,torch.nn.modules.batchnorm._BatchNorm):
                momenta[sub] = sub.momentum
                sub.reset_running_stats()
                sub.momentum = None
                sub.train()
    # Balanced calibration on train/adapt only, validation remains held out.
    for j in range(PAGES):
        ix = torch.arange(8)*PAGES+j
        images = torch.cat((source["images"][ix],adapt["images"][ix])).cuda()
        v3.model(images,freeze_codebook=True)
    v3.model.eval()
    out = {}
    # Encoder-BN calibration changes assignments: refresh even this diagnostic map.
    current_source = encode(v3,source)["indices"]
    labels = torch.arange(16).expand_as(current_source)
    code_to_label = torch.full((16,),-1,dtype=torch.long)
    for code in range(16):
        observed = labels[current_source == code]
        if observed.numel():
            code_to_label[code] = observed.bincount(minlength=16).argmax()
    for name,data in [("seen",seen),("ood",ood)]:
        enc = encode(v3,data)
        out[name] = color_report(data["images"],enc["recon"],data["styles"])
        out[name]["indices"] = enc["indices"].tolist()
        out[name]["current_source_code_to_label"] = code_to_label.tolist()
        out[name]["source_mapping_recognition"] = (
            code_to_label[enc["indices"]] == torch.arange(16)
        ).float().mean().item()
    for module,momentum in momenta.items():
        module.momentum = momentum
    v3.model.load_state_dict(state)
    v3.model.eval()
    return out


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    config=load_yaml(RUN_A/"config.yaml")
    v3=FrozenV3(config["v3_root"],config["v3_config"],config["v3_checkpoint"],torch.device("cuda"),False,True)
    # Register the same upstream foreground module used by audit.py.
    import sys
    sys.path.insert(0,str(v3.v3_root))
    initial={k:v.cpu().clone() for k,v in v3.model.state_dict().items()}
    source=balanced_pages(config["source_replay_train_dir"])
    seen=balanced_pages(config["source_replay_val_dir"])
    ood=balanced_pages(config["ood_val_dir"])
    adapt=balanced_pages(config["ood_adapt_dir"])
    assert not set(adapt["paths"]) & set(ood["paths"])
    dump({"adapt_calibration_paths":adapt["paths"],"pages_per_style":PAGES},"calibration_manifest.json")
    result={"states":{},"note":"No model optimization. Gradient ratios use 4 balanced batches. Temporary BN buffer calibration uses source train + OOD adapt, never validation. Restored after each probe."}
    for tag,run,filename in [("initial",RUN_A,None),("A_best",RUN_A,"best_1.pt"),("B_best",RUN_B,"best_1.pt")]:
        state=initial if filename is None else torch.load(run/filename,map_location="cpu")["v3_model"]
        v3.model.load_state_dict(state);v3.model.eval()
        source_enc=encode(v3,source)
        mapping=torch.tensor([source_enc["indices"][:,i].mode().values for i in range(16)])
        code_to_label=mapping.argsort()
        out={"gradients":gradient_probe(v3,source,ood,state),"bn_calibration":{}}
        for name,encoder_too in [("decoder_only",False),("encoder_decoder",True)]:
            recal=recalibrate(v3,source,adapt,seen,ood,state,encoder_too)
            for split in ("seen","ood"):
                indices=torch.tensor(recal[split].pop("indices"))
                recal[split]["precalibration_mapping_recognition"]=(code_to_label[indices]==torch.arange(16)).float().mean().item()
            out["bn_calibration"][name]=recal
        assert all(torch.equal(v.cpu(),state[k]) for k,v in v3.model.state_dict().items())
        result["states"][tag]=out
        dump(result,"mechanisms.json")
        print(tag,"grad",[r["groups"]["decoder."] for r in out["gradients"]],
              "BN",{k:{s:{m:v[s][m] for m in ("mse","foreground_chroma_rmse","source_mapping_recognition")} for s in ("seen","ood")} for k,v in out["bn_calibration"].items()},flush=True)


if __name__ == "__main__":
    main()
