#!/usr/bin/env python3
"""Rewrite offload configs from old-tree node names to the upgraded tree's names.

The upgraded llama.cpp names tensors the old tree left unnamed (attention output
projection is `attn_out-N`; for Qwen2.5 even Qcur was unnamed). The old checkpoints
recorded those as positional `node_<graph index>`. A plan written against old names
silently loses those nodes to the CPU on the new binary — supports_op never matches
them and nothing warns.

Alignment: the old checkpoint keeps graph order per geometry, and `node_<i>` indices
are monotone in layer order, so for one (K,N) geometry the k-th unnamed node of a
layer is the k-th unnamed *family* of that geometry in llama.cpp's fixed per-layer op
order (Q, K, V, attn_out, gate, up, down). Semantic names shared by both trees act as
anchors and are checked, never rewritten.
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

CANON = ["Qcur","Kcur","Vcur","attn_out","attn_output","kqv_out","ffn_gate","ffn_up","ffn_out","ffn_down",
         "ffn_gate_inp","ffn_moe","result_output","output"]
def fam_rank(f):
    return CANON.index(f) if f in CANON else len(CANON)+hash(f)%1000

def split_name(n):
    m=re.fullmatch(r"(.+?)-(\d+)", n)
    return (m.group(1), int(m.group(2))) if m else (n, None)

def load_seen(path):
    by_kn=defaultdict(set); names=set()
    for line in Path(path).read_text().splitlines():
        p=line.split()
        if len(p)!=2: continue
        k,n,_m=p[1].split("x"); by_kn[(int(k),int(n))].add(p[0]); names.add(p[0])
    return by_kn, names

def old_geometries(ckpt):
    c=json.loads(Path(ckpt).read_text()); out=[]
    def walk(o):
        if isinstance(o,dict):
            g=o.get("geometry") or o.get("shape"); nodes=o.get("nodes")
            if isinstance(nodes,list) and isinstance(g,str) and nodes:
                k,n,_m=[int(x) for x in re.split(r"[,x]",g)]; out.append(((k,n),[str(x) for x in nodes]))
            for v in o.values(): walk(v)
        elif isinstance(o,list):
            for v in o: walk(v)
    walk(c); return out

def build_map(ckpts, by_kn, seen_names):
    mapping={}; problems=[]; dropped=set()
    # 层数取自新图的具名张量 (如 Qcur-27 -> 28 层)。旧方案里的锚点未必覆盖所有层
    # (方案可能不选最后一层的 ffn), 用它们数层会少一层, 让 node_N 除不尽层数而整组跳过。
    n_layers=0
    for x in seen_names:
        f,l=split_name(x)
        if l is not None and not x.startswith("node_"): n_layers=max(n_layers,l+1)
    for ck in ckpts:
        for (k,n),nodes in old_geometries(ck):
            # 旧 checkpoint 的几何串是 (N,K,M) 顺序, seen 是 (K,N,M); 两个方向都试,
            # 有语义锚点时选包含锚点的那个方向 (ffn_up/gate 与 ffn_out 互为转置, 不能靠形状分)
            old_sem={x for x in nodes if not x.startswith("node_")}
            # 旧 checkpoint 几何是 (N,K); seen 是 (K,N)。正确的键是转置 (n,k), 只有它不存在时才退到 (k,n)。
            # 之前先查 (k,n) 让 gemma 的 attn_out (2048->2560) 被错配到 Qcur (2560->2048) 上。
            cands=[c for c in ((n,k),(k,n)) if by_kn.get(c)]
            if old_sem: cands=[c for c in cands if old_sem & by_kn[c]] or cands
            if not cands:
                # 新图里没有这个几何 (典型: flash-attn 把 KQ/KQV 矩阵乘吸收进 FLASH_ATTN_EXT), 这些节点无法 offload
                dropped.update(nodes); problems.append(f"{ck.name} 几何 {k}x{n}: 新图无此形状, {len(nodes)} 个节点不可 offload (将从配置中移除)"); continue
            new_names=by_kn[cands[0]]
            missing_anchor=[x for x in old_sem if x not in new_names]
            if missing_anchor: problems.append(f"{ck.name} {k}x{n}: 旧语义名在新图缺失 {missing_anchor[:3]}")
            unnamed=sorted([x for x in nodes if x.startswith("node_")], key=lambda s:int(s[5:]))
            if not unnamed: continue
            # 新图该几何下, 不属于旧语义家族的家族 = node_N 的目标家族
            old_fams={split_name(x)[0] for x in old_sem}
            new_fams=sorted({split_name(x)[0] for x in new_names if split_name(x)[1] is not None and not x.startswith("node_")} - old_fams, key=fam_rank)
            # 新图里没被上游命名、仍叫 node_<idx> 的算子: 按索引排序即层序, 当作排在所有具名家族之后的伪家族
            new_pos=sorted([x for x in new_names if re.fullmatch(r"node_\d+",x)], key=lambda s:int(s[5:]))
            if new_pos: new_fams.append("<node>")
            if not new_fams: problems.append(f"{ck.name} {k}x{n}: {len(unnamed)} 个 node_N 但新图无剩余家族"); continue
            per_layer=len(unnamed)/n_layers if n_layers else 0
            if n_layers==0 or abs(per_layer-round(per_layer))>1e-9 or round(per_layer)!=len(new_fams):
                problems.append(f"{ck.name} {k}x{n}: node_N {len(unnamed)} / 层数 {n_layers} = {per_layer:.2f}, 新家族 {new_fams}")
                continue
            per_layer=int(round(per_layer))
            for r,x in enumerate(unnamed):
                layer=r//per_layer; slot=r%per_layer
                fam=new_fams[slot]
                if fam=="<node>":
                    if layer>=len(new_pos): problems.append(f"{ck.name} {k}x{n}: 新图 node_* 只有 {len(new_pos)} 个, 层 {layer} 越界"); continue
                    tgt=new_pos[layer]
                else: tgt=f"{fam}-{layer}"
                if tgt not in new_names: problems.append(f"{ck.name} {k}x{n}: 目标 {tgt} 不在新图"); continue
                if x in mapping and mapping[x]!=tgt: problems.append(f"{x}: 冲突 {mapping[x]} vs {tgt}")
                mapping[x]=tgt
    return mapping, problems, dropped

def main():
    ap=argparse.ArgumentParser()
    for a in ("--seen-dir","--ckpt-dir","--config-in","--config-out"): ap.add_argument(a,required=True)
    ap.add_argument("--stems",nargs="+",required=True); ap.add_argument("--verbose",action="store_true")
    a=ap.parse_args()
    cin,cout,ck,sd=map(Path,(a.config_in,a.config_out,a.ckpt_dir,a.seen_dir))
    ok=bad=0
    for stem in a.stems:
        sp=sd/f"{stem}.txt"
        if not sp.exists(): print(f"  {stem}: 缺 seen"); bad+=1; continue
        by_kn,names=load_seen(sp)
        ckpts=[p for p in (ck/f"checkpoint_prefill-100-{stem}.gguf.json", ck/f"checkpoint_{stem}.gguf.json") if p.exists()]
        mapping,problems,dropped=build_map(ckpts,by_kn,names)
        files=sorted(cin.glob(f"**/{stem}__*.json")); left=0; miss=0; wrote=0; ndrop=0
        for f in files:
            c=json.loads(f.read_text())
            def fix(lst):
                nonlocal_drop=[x for x in lst if x in dropped]
                out=[mapping.get(x,x) for x in lst if x not in dropped]
                return out, len(nonlocal_drop)
            for key in ("prefill_offload_nodes","loaded_nodes","offload_nodes","ac_layout_perf_nodes","ac_layout_perf_nodes_prefill"):
                if key in c:
                    c[key],nd=fix(c[key])
                    if key in ("prefill_offload_nodes","loaded_nodes"): ndrop+=nd
            if "op_npu_cores" in c:
                keep=[]
                for it in c["op_npu_cores"]:
                    raw=re.sub(r'^\^|\$$','',it["pattern"]).replace("\\","")
                    if raw in dropped: continue
                    keep.append({"pattern":"^"+re.escape(mapping.get(raw,raw))+"$","core_mask":it["core_mask"]})
                c["op_npu_cores"]=keep
            for key in ("prefill_offload_nodes","loaded_nodes"):
                left+=sum(1 for x in c.get(key,[]) if x.startswith("node_")); miss+=sum(1 for x in c.get(key,[]) if x not in names)
            out=cout/f.relative_to(cin); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(c,indent=2)+"\n"); wrote+=1
        hard=[p for p in problems if "不可 offload" not in p]
        # 新图里仍叫 node_<idx> 的名字 (Qwen2.5 的 attn_out 上游至今没命名) 是合法目标, 不算残留;
        # 唯一的硬判据是: 配置里每个名字都必须真实存在于新图 (miss==0)。
        good = miss==0 and not hard
        ok+=good; bad+=(not good)
        print(f"  {stem:30s} 映射 {len(mapping):3d}  改写 {wrote:2d}  新图仍为node_N {left:3d}  新图查无 {miss:3d}  移除(新图无此几何) {ndrop:3d}  硬问题 {len(hard)}  [{'OK' if good else '检查'}]")
        for p in problems[: (20 if a.verbose else 3)]: print("      -",p)
    print(f"\n  合计 OK {ok} / 需检查 {bad}"); return 0 if bad==0 else 1
if __name__=="__main__": sys.exit(main())
