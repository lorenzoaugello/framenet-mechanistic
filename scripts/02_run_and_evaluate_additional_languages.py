#!/usr/bin/env python3
import os,json,random,itertools,hashlib,platform,gc,math,time,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,torch
from tqdm.auto import tqdm
SEED=0; SEEDS=[0,1,2,3,4]; DEVICE="cuda" if torch.cuda.is_available() else "cpu"
MODELS={"llamax3-8b": "LLaMAX/LLaMAX3-8B","qwen3-8b": "Qwen/Qwen3-8B-Base","gemma-2-2b":"google/gemma-2-2b","qwen2.5-7b":"Qwen/Qwen2.5-7B","mistral-7b":"mistralai/Mistral-7B-v0.3","llama-3.1-8b":"meta-llama/Llama-3.1-8B"}
BASE_LANGS=["en","it","de","zh"]
ADDED_LANGS=["ga","la","sw","yo"]
LANGS=BASE_LANGS+ADDED_LANGS
CFG=dict(gate_acc=.70,min_margin=1.,effect_threshold=.5,chance=1/8,chance_equivalence_margin=.05,equivalence_delta=.10,n_boot=5000,max_subsets_per_k=20,max_patch_pairs_per_ordered_frame_pair=2,batch_size=16)
DATASET_VERSION="dataset_v2_multilingual"

def parse_args():
 p=argparse.ArgumentParser(description="Run model scoring and causal patching")
 p.add_argument("--output-dir",default="frames_multilingual_output")
 p.add_argument("--dataset-version",default=DATASET_VERSION)
 p.add_argument("--run-id",default=time.strftime("run_%Y%m%d_%H%M%S",time.gmtime()))
 p.add_argument("--mode",choices=["pilot","confirmatory"],default="pilot")
 p.add_argument("--models",nargs="+",choices=list(MODELS),default=["gemma-2-2b"])
 p.add_argument("--languages",nargs="+",choices=LANGS,default=LANGS)
 p.add_argument("--seeds",nargs="+",type=int,default=[0])
 p.add_argument("--batch-size",type=int,default=16)
 p.add_argument("--max-patch-pairs",type=int,default=2)
 p.add_argument("--language-config",required=True,help="Reviewed language assets JSON created/completed alongside the translation table.")
 p.add_argument("--resume",action="store_true",help="Reuse saved behavior and continue incomplete patch runs.")
 p.add_argument("--hf-token",default=os.environ.get("HF_TOKEN"),help="Prefer HF_TOKEN environment variable or hf auth login")
 p.add_argument("--dtype",choices=["auto","bfloat16","float16","float32"],default="auto")
 return p.parse_args()
args=parse_args(); MODE=args.mode
ROOT_DIR=Path(args.output_dir).expanduser().resolve(); DATA_DIR=ROOT_DIR/"data"
OUT_DIR=ROOT_DIR/"runs"/args.run_id; EVAL_DIR=ROOT_DIR/"evaluation"/args.run_id
OUT_DIR.mkdir(parents=True,exist_ok=True); EVAL_DIR.mkdir(parents=True,exist_ok=True)
CFG["batch_size"]=args.batch_size; CFG["max_patch_pairs_per_ordered_frame_pair"]=args.max_patch_pairs
DTYPES={"bfloat16":torch.bfloat16,"float16":torch.float16,"float32":torch.float32}
DTYPE=(torch.bfloat16 if DEVICE=="cuda" and torch.cuda.is_bf16_supported() else torch.float16 if DEVICE=="cuda" else torch.float32) if args.dtype=="auto" else DTYPES[args.dtype]
if DEVICE=="cpu" and DTYPE!=torch.float32: raise ValueError("CPU execution requires --dtype float32")
frames_out=DATA_DIR/f"frames_{args.dataset_version}.csv"; levels_out=DATA_DIR/f"component_levels_{args.dataset_version}.csv"
examples_out=DATA_DIR/f"component_examples_{args.dataset_version}.csv"; labels_out=DATA_DIR/f"frame_labels_{args.dataset_version}.csv"
for f in (frames_out,levels_out,examples_out,labels_out):
 if not f.exists(): raise FileNotFoundError(f"Missing {f}; run 01_preprocess_frames.py with the same --output-dir and --dataset-version")
frames_df=pd.read_csv(frames_out); levels=pd.read_csv(levels_out); examples=pd.read_csv(examples_out); labels=pd.read_csv(labels_out)
def parse_list(x):
 if isinstance(x,list): return x
 if pd.isna(x) or x=="": return []
 try: return json.loads(x)
 except Exception: return [v.strip().strip("\'\"") for v in str(x).strip("[]").split(",")]
for col in ("component_ids","component_texts"):
 if col in examples: examples[col]=examples[col].map(parse_list)
print("Torch",torch.__version__,"device",DEVICE,"dtype",DTYPE,"data",DATA_DIR,"runs",OUT_DIR)

def slot(en, it, de, zh):
    return dict(en=en.split("|"), it=it.split("|"), de=de.split("|"), zh=zh.split("|"))

FRAMES = {
 "commerce": dict(domain="economic", fn="Commerce_buy", fes=["Buyer","Goods","Money"],
    label=dict(en="purchase", it="acquisto", de="Kauf", zh="购买"),
    slots=[slot("customer|client|shopper", "cliente|acquirente|consumatore", "Kunde|Käufer|Kundin", "顾客|买家|消费者"),
           slot("jacket|laptop|bicycle", "giacca|computer portatile|bicicletta", "Jacke|Laptop|Fahrrad", "夹克|笔记本电脑|自行车"),
           slot("cash register|receipt|price tag", "cassa|scontrino|cartellino del prezzo", "Kasse|Kassenbon|Preisschild", "收银台|收据|价签")]),
 "employment": dict(domain="economic", fn="Hiring", fes=["Employer","Employee","Position"],
    label=dict(en="hiring", it="assunzione", de="Einstellung", zh="招聘"),
    slots=[slot("company|firm|agency", "azienda|ditta|agenzia", "Firma|Unternehmen|Agentur", "公司|企业|机构"),
           slot("applicant|candidate|graduate", "candidato|richiedente|laureato", "Bewerber|Kandidat|Absolvent", "应聘者|候选人|毕业生"),
           slot("vacancy|job offer|position", "posto vacante|offerta di lavoro|posizione", "Stelle|Stellenangebot|Position", "职位|招聘启事|岗位")]),
 "travel": dict(domain="spatial", fn="Travel", fes=["Traveler","Mode_of_transportation","Goal"],
    label=dict(en="journey", it="viaggio", de="Reise", zh="旅行"),
    slots=[slot("tourist|passenger|traveller", "turista|passeggero|viaggiatore", "Tourist|Passagier|Reisender", "游客|乘客|旅行者"),
           slot("train|plane|ship", "treno|aereo|nave", "Zug|Flugzeug|Schiff", "火车|飞机|轮船"),
           slot("station|airport|harbour", "stazione|aeroporto|porto", "Bahnhof|Flughafen|Hafen", "车站|机场|港口")]),
 "delivery": dict(domain="spatial", fn="Delivery", fes=["Deliverer","Theme","Goal"],
    label=dict(en="delivery", it="consegna", de="Lieferung", zh="送货"),
    slots=[slot("courier|driver|postman", "corriere|autista|postino", "Kurier|Fahrer|Briefträger", "快递员|司机|邮递员"),
           slot("parcel|package|letter", "pacco|pacchetto|lettera", "Paket|Päckchen|Brief", "包裹|包|信件"),
           slot("address|doorstep|mailbox", "indirizzo|ingresso|cassetta delle lettere", "Adresse|Haustür|Briefkasten", "地址|门口|信箱")]),
 "conversation": dict(domain="social", fn="Chatting", fes=["Interlocutor_1","Interlocutor_2","Topic"],
    label=dict(en="conversation", it="conversazione", de="Gespräch", zh="对话"),
    slots=[slot("speaker|talker|narrator", "parlante|oratore|narratore", "Sprecher|Redner|Erzähler", "说话者|演讲者|叙述者"),
           slot("listener|interlocutor|audience", "ascoltatore|interlocutore|pubblico", "Zuhörer|Gesprächspartner|Publikum", "听众|对话者|观众"),
           slot("topic|message|question", "argomento|messaggio|domanda", "Thema|Nachricht|Frage", "话题|信息|问题")]),
 "teaching": dict(domain="social", fn="Education_teaching", fes=["Teacher","Student","Subject"],
    label=dict(en="lesson", it="lezione", de="Unterricht", zh="课程"),
    slots=[slot("teacher|professor|tutor", "insegnante|professore|tutor", "Lehrer|Professor|Tutor", "老师|教授|辅导员"),
           slot("student|pupil|learner", "studente|alunno|allievo", "Student|Schüler|Lernender", "学生|学员|学习者"),
           slot("grammar|mathematics|history", "grammatica|matematica|storia", "Grammatik|Mathematik|Geschichte", "语法|数学|历史")]),
 "meal": dict(domain="physical", fn="Ingestion", fes=["Ingestor","Ingestibles","Instrument"],
    label=dict(en="meal", it="pasto", de="Mahlzeit", zh="用餐"),
    slots=[slot("guest|diner|child", "ospite|commensale|bambino", "Gast|Esser|Kind", "客人|食客|孩子"),
           slot("soup|pasta|salad", "zuppa|pasta|insalata", "Suppe|Nudeln|Salat", "汤|面条|沙拉"),
           slot("table|plate|fork", "tavolo|piatto|forchetta", "Tisch|Teller|Gabel", "桌子|盘子|叉子")]),
 "damage": dict(domain="physical", fn="Damaging", fes=["Cause","Patient","Result"],
    label=dict(en="damage", it="danno", de="Schaden", zh="损坏"),
    slots=[slot("storm|vandal|flood", "tempesta|vandalo|alluvione", "Sturm|Vandale|Flut", "风暴|破坏者|洪水"),
           slot("window|roof|fence", "finestra|tetto|recinzione", "Fenster|Dach|Zaun", "窗户|屋顶|栅栏"),
           slot("crack|hole|wreckage", "crepa|buco|macerie", "Riss|Loch|Trümmer", "裂缝|洞|残骸")]),
}
DOMAIN = {f: s["domain"] for f, s in FRAMES.items()}

T = {  # template per language
 "en": dict(head="Participants: ", sep="; ", end=".\n", q="The event that involves them is called:", ls=" "),
 "it": dict(head="Partecipanti: ", sep="; ", end=".\n", q="L'evento che li coinvolge si chiama:", ls=" "),
 "de": dict(head="Beteiligte: ", sep="; ", end=".\n", q="Das Ereignis, das sie verbindet, heißt:", ls=" "),
 "zh": dict(head="参与者：", sep="；", end="。\n", q="涉及它们的事件称为：", ls=""),
}
DEMOS = {  # unrelated frames, fixed order, identical in clean and corrupt prompts
 "en": [(["bride","groom","ring"],"wedding"), (["farmer","wheat","tractor"],"harvest"), (["singer","stage","audience"],"concert")],
 "it": [(["sposa","sposo","anello"],"matrimonio"), (["contadino","grano","trattore"],"raccolto"), (["cantante","palco","pubblico"],"concerto")],
 "de": [(["Braut","Bräutigam","Ring"],"Hochzeit"), (["Bauer","Weizen","Traktor"],"Ernte"), (["Sänger","Bühne","Publikum"],"Konzert")],
 "zh": [(["新娘","新郎","戒指"],"婚礼"), (["农民","小麦","拖拉机"],"收获"), (["歌手","舞台","观众"],"音乐会")],
}

# Load candidate labels and prompt wording after the base dictionaries exist.
with open(args.language_config, encoding="utf-8") as _f:
    LANGUAGE_ASSETS=json.load(_f)
for _lang in ADDED_LANGS:
    if _lang not in LANGUAGE_ASSETS.get("languages", {}):
        raise ValueError(f"Missing language assets for {_lang} in {args.language_config}")
    _asset=LANGUAGE_ASSETS["languages"][_lang]
    if LANGUAGE_ASSETS.get("translation_status") != "dictionary_assisted_unreviewed_draft":
        raise ValueError("Unexpected language asset translation_status")
    _labels=_asset.get("frame_labels", {})
    if set(_labels) != set(FRAMES):
        raise ValueError(f"{_lang}: frame_labels must contain exactly {sorted(FRAMES)}")
    for _fid in FRAMES:
        FRAMES[_fid]["label"][_lang]=_labels[_fid]
    _template=_asset.get("prompt_template", {})
    if not all(_template.get(k) for k in ("head","sep","end","question")):
        raise ValueError(f"{_lang}: incomplete prompt_template")
    T[_lang]=dict(head=_template["head"],sep=_template["sep"],end=_template["end"],
                  q=_template["question"],ls=_template.get("label_separator"," "))
    _demos=_asset.get("demonstrations", [])
    if len(_demos) != 3 or any(len(d.get("components", [])) != 3 or not d.get("label") for d in _demos):
        raise ValueError(f"{_lang}: provide exactly three demonstrations, each with three components and a label")
    DEMOS[_lang]=[(d["components"],d["label"]) for d in _demos]

def validate_lexicon():
    for f, s in FRAMES.items():
        assert len(s["slots"]) == 3
        for lang in LANGS:
            assert lang in s["label"] and lang in T and lang in DEMOS, (f, lang)
            allf = []
            for sl in s["slots"]:
                if lang in sl:
                    assert len(sl[lang]) == 3, (f, lang)
                    allf += sl[lang]
            if allf:
                assert len(set(allf)) == len(allf), f"duplicate filler in {f}/{lang}"
    print("lexicon OK:", len(FRAMES), "frames,", len(set(DOMAIN.values())), "domains,", len(LANGS), "languages")
validate_lexicon()

def validate_framenet():
    """Optional provenance check: do the mapped FrameNet frames/FEs exist? Fix the 'fn'/'fes' fields if not."""
    import nltk; nltk.download("framenet_v17", quiet=True)
    from nltk.corpus import framenet as fn
    for f, s in FRAMES.items():
        try: fr = fn.frame(s["fn"])
        except Exception: print(f, "-> frame not found:", s["fn"]); continue
        miss = [x for x in s["fes"] if x not in fr.FE]
        print(f, s["fn"], "OK" if not miss else f"FEs not found: {miss}")
# validate_framenet()
from itertools import combinations

def render_prompt(units, lang, demos=True):
    t=T[lang]; out=""
    if demos:
        for parts,label in DEMOS[lang]:
            out += t["head"] + t["sep"].join(parts) + t["end"] + t["q"] + t["ls"] + label + "\n\n"
    test_start=len(out)
    out += t["head"]
    spans=[]
    for i,u in enumerate(units):
        if i: out += t["sep"]
        a=len(out); out+=str(u); spans.append((a,len(out)))
    out += t["end"] + t["q"]
    return out, spans, test_start

def selected_subsets(n, seed, cap=CFG["max_subsets_per_k"]):
    rng=random.Random(seed); out=[]
    for k in range(n+1):
        total=math.comb(n,k)
        if total<=cap:
            chosen=list(combinations(range(n),k))
        elif k==0:
            chosen=[()]
        elif k==n:
            chosen=[tuple(range(n))]
        else:
            masks=set()
            while len(masks)<cap:
                masks.add(tuple(sorted(rng.sample(range(n),k))))
            chosen=sorted(masks)
        out.extend((k,mask) for mask in chosen)
    return out

def build_conditions(levels, examples, lang, split, seed):
    rows=[]
    data=examples[(examples.lang==lang)&(examples.split==split)]
    for (f,lvl),g in levels.groupby(["frame_id","level_id"],sort=True):
        ordered=g.sort_values("order")
        cids=ordered.component_id.tolist(); n=len(cids)
        scen=data[(data.frame_id==f)&(data.level_id==lvl)]
        by_scenario={sid:dict(zip(sg.component_id,sg.text)) for sid,sg in scen.groupby("scenario_id")}
        subsets=selected_subsets(n, seed + sum(map(ord,str(lvl))))
        for sid,vals in by_scenario.items():
            for k,mask in subsets:
                chosen=[cids[i] for i in mask]
                if any(cid not in vals for cid in chosen): continue
                prompt,spans,tstart=render_prompt([vals[cid] for cid in chosen],lang)
                rows.append(dict(item_id=f"{f}|{lvl}|{sid}|{','.join(map(str,mask))}",
                    frame_id=f,level_id=lvl,scenario_id=sid,lang=lang,k=k,
                    subset_mask=','.join(map(str,mask)),component_ids=chosen,
                    component_texts=[vals[cid] for cid in chosen],prompt=prompt,split=split,
                    char_spans=spans,test_start=tstart))
    return pd.DataFrame(rows)
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model(model_id):
    tok=AutoTokenizer.from_pretrained(model_id,use_fast=True,token=args.hf_token)
    tok.padding_side="left"
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    kw={"torch_dtype":DTYPE}
    if DEVICE=="cuda": kw["device_map"]="cuda"
    if "gemma-2" in model_id: kw["attn_implementation"]="eager"
    model=AutoModelForCausalLM.from_pretrained(model_id,token=args.hf_token,**kw).eval()
    for p in model.parameters(): p.requires_grad_(False)
    return tok,model

get_layers=lambda m:m.model.layers

@torch.no_grad()
def batch_last_logits(model, input_ids, attention_mask):
    h=model.model(input_ids=input_ids,attention_mask=attention_mask,use_cache=False).last_hidden_state[:,-1]
    logits=model.lm_head(h).float()
    cap=getattr(model.config,"final_logit_softcapping",None)
    if cap: logits=torch.tanh(logits/cap)*cap
    return logits

def label_first_ids(tok,lang,prompt_example):
    base = tok(prompt_example)["input_ids"]
    out = {}
    details = {}

    for frame in FRAMES:
        label = FRAMES[frame]["label"][lang]
        full = tok(
            prompt_example + T[lang]["ls"] + label
        )["input_ids"]

        if full[:len(base)] != base:
            raise AssertionError(f"Label boundary mismatch for {frame}/{lang}")

        token_id = full[len(base)]
        out[frame] = token_id
        details[frame] = {
            "label": label,
            "token_id": token_id,
            "token": tok.convert_ids_to_tokens([token_id])[0],
        }

    counts = pd.Series(list(out.values())).value_counts()
    collisions = sorted(
        frame for frame, token_id in out.items()
        if counts[token_id] > 1
    )

    if collisions:
        raise AssertionError(
            f"First-token collisions for {lang}: {collisions}; "
            f"all labels/tokens: {details}"
        )

    return out

@torch.no_grad()
def score_conditions(model,tok,conditions,lang,batch_size=CFG["batch_size"]):
    labels=label_first_ids(tok,lang,conditions.iloc[0].prompt)
    cand_frames=list(labels); cand=torch.tensor([labels[f] for f in cand_frames],device=DEVICE)
    rows=[]
    for start in range(0,len(conditions),batch_size):
        batch=conditions.iloc[start:start+batch_size]
        enc=tok(batch.prompt.tolist(),return_tensors="pt",padding=True,add_special_tokens=True)
        ids=enc.input_ids.to(DEVICE); mask=enc.attention_mask.to(DEVICE)
        logits=batch_last_logits(model,ids,mask)
        scores=logits[:,cand]
        pred_idx=scores.argmax(-1).cpu().tolist()
        for j,(_,r) in enumerate(batch.iterrows()):
            pred=cand_frames[pred_idx[j]]; target=r.frame_id
            target_score=float(scores[j,cand_frames.index(target)])
            other=float(torch.cat([scores[j,:cand_frames.index(target)],scores[j,cand_frames.index(target)+1:]]).max())
            rows.append(dict(item_id=r.item_id,frame_id=target,level_id=r.level_id,
                scenario_id=r.scenario_id,lang=lang,k=r.k,subset_mask=r.subset_mask,
                component_ids="|".join(r.component_ids),split=r.split,prediction=pred,
                correct=int(pred==target),margin=target_score-other))
    return pd.DataFrame(rows)
def encode_patch_prompt(tok,units,lang):
    text,char_spans,tstart=render_prompt(units,lang)
    enc=tok(text,return_offsets_mapping=True)
    ids=enc["input_ids"]; off=enc["offset_mapping"]
    spans=[]
    for a,b in char_spans:
        pos=[i for i,(x,y) in enumerate(off) if y>x and x<b and y>a]
        if not pos: return None
        spans.append(pos)
    flat=[p for s in spans for p in s]
    if len(set(flat))!=len(flat) or len(ids)-1 in flat: return None
    ts=[i for i,(a,b) in enumerate(off) if b>a and a<tstart+1 and b>tstart]
    return dict(ids=ids,spans=spans,tstart=ts[0] if ts else 0)

def same_outside(a,b):
    if len(a["ids"])!=len(b["ids"]) or a["spans"]!=b["spans"]: return False
    mask=np.ones(len(a["ids"]),bool)
    for s in a["spans"]: mask[s]=False
    return np.array_equal(np.asarray(a["ids"])[mask],np.asarray(b["ids"])[mask])

@torch.no_grad()
def cache_acts(model,ids):
    layers=get_layers(model); saved=[None]*len(layers); hooks=[]
    def make_hook(i):
        def hook(mod,inp,out):
            h=out[0] if isinstance(out,tuple) else out
            saved[i]=h[0].detach()
        return hook
    for i,layer in enumerate(layers): hooks.append(layer.register_forward_hook(make_hook(i)))
    try:
        x=torch.tensor(ids,device=DEVICE)[None]
        mask=torch.ones_like(x)
        logits=batch_last_logits(model,x,mask)[0]
    finally:
        for h in hooks:h.remove()
    return torch.stack(saved),logits

def patch_logits(model,base_ids,rows):
    # rows are (layer, positions, donor_activations); one batch row per layer intervention.
    layers=get_layers(model); by_layer=defaultdict(list)
    for r,(layer,pos,src) in enumerate(rows): by_layer[layer].append((r,pos,src))
    hooks=[]
    for layer,items in by_layer.items():
        def hook(mod,inp,out,items=items):
            h=(out[0] if isinstance(out,tuple) else out).clone()
            for r,pos,src in items: h[r,pos]=src.to(h.dtype)
            return (h,)+tuple(out[1:]) if isinstance(out,tuple) else h
        hooks.append(layers[layer].register_forward_hook(hook))
    try:
        x=torch.tensor(base_ids,device=DEVICE)[None].repeat(len(rows),1)
        mask=torch.ones_like(x)
        return batch_last_logits(model,x,mask)
    finally:
        for h in hooks:h.remove()

def effect_curve(model,base_ids,donor_cache,positions,tA,tB):
    pos=torch.tensor(positions,device=DEVICE,dtype=torch.long)
    logits=patch_logits(model,base_ids,[(l,pos,donor_cache[l,pos]) for l in range(donor_cache.shape[0])])
    return (logits[:,tA]-logits[:,tB]).float().cpu().numpy()

@torch.no_grad()
def patch_pair(model,tok,A,B,labels,lang,min_margin=CFG["min_margin"]):
    ea=encode_patch_prompt(tok,A.component_texts,lang); eb=encode_patch_prompt(tok,B.component_texts,lang)
    if ea is None or eb is None or not same_outside(ea,eb): return None
    tA,tB=labels[A.frame_id],labels[B.frame_id]
    ca,la=cache_acts(model,ea["ids"]); cb,lb=cache_acts(model,eb["ids"])
    cand=torch.tensor(list(labels.values()),device=DEVICE)
    fa=list(labels)
    if fa[int(la[cand].argmax())]!=A.frame_id or fa[int(lb[cand].argmax())]!=B.frame_id: return None
    yA=float(la[tA]-la[tB]); yB=float(lb[tA]-lb[tB])
    if yA<=min_margin or yB>=-min_margin: return None
    den=yA-yB; groups={f"unit_{i}":s for i,s in enumerate(ea["spans"])}
    groups["all_units"]=sorted(set(sum(ea["spans"],[])))
    groups["last"]=[len(ea["ids"])-1]
    groups["all_test"]=list(range(ea["tstart"],len(ea["ids"])))
    D={}; N={}
    for name,pos in groups.items():
        if not pos: continue
        d=(effect_curve(model,eb["ids"],ca,pos,tA,tB)-yB)/den
        n=(yA-effect_curve(model,ea["ids"],cb,pos,tA,tB))/den
        D[name]=d; N[name]=n
    meta=dict(frame_pair=f"{A.frame_id}>{B.frame_id}",frame_A=A.frame_id,frame_B=B.frame_id,
        item_A=A.item_id,item_B=B.item_id,level_id=A.level_id,k=A.k,subset_mask=A.subset_mask,
        yA=yA,yB=yB,retained=1)
    return D,N,meta
@torch.no_grad()
def placebo_same_frame(model,tok,B,B2,labels,frameA,frameB,lang,yA,yB):
    eb=encode_patch_prompt(tok,B.component_texts,lang)
    e2=encode_patch_prompt(tok,B2.component_texts,lang)
    if eb is None or e2 is None or not same_outside(eb,e2): return None
    cache2,_=cache_acts(model,e2["ids"]); den=yA-yB
    tA,tB=labels[frameA],labels[frameB]
    groups={"all_units":sorted(set(sum(eb["spans"],[]))),"last":[len(eb["ids"])-1]}
    out={}
    for name,pos in groups.items():
        logits=patch_logits(model,eb["ids"],[(l,torch.tensor(pos,device=DEVICE),cache2[l,torch.tensor(pos,device=DEVICE)]) for l in range(cache2.shape[0])])
        out[name]=((logits[:,tA]-logits[:,tB]-yB)/den).float().cpu().numpy()
    return out

def candidate_patch_pairs(conditions,levels,tok,lang,seed,max_pairs=CFG["max_patch_pairs_per_ordered_frame_pair"]):
    # Full-set prompts let us patch every component position separately in one counterfactual pair.
    c=conditions[conditions.lang==lang].copy()
    counts=levels.groupby(["frame_id","level_id"]).component_id.nunique().to_dict()
    c["n_units"]=c.apply(lambda r:counts[(r.frame_id,r.level_id)],axis=1)
    c=c[c.k==c.n_units]
    pairs=[]; rng=random.Random(seed)
    keys=["level_id","k","subset_mask"]
    for _,g in c.groupby(keys):
        frames=sorted(g.frame_id.unique())
        for fA,fB in itertools.permutations(frames,2):
            ga=g[g.frame_id==fA]; gb=g[g.frame_id==fB]
            cand=list(itertools.product(ga.index,gb.index)); rng.shuffle(cand)
            accepted=0
            for ia,ib in cand:
                A=ga.loc[ia]; B=gb.loc[ib]
                ea=encode_patch_prompt(tok,A.component_texts,lang)
                eb=encode_patch_prompt(tok,B.component_texts,lang)
                if ea is None or eb is None or not same_outside(ea,eb): continue
                pairs.append((A,B)); accepted+=1
                if accepted>=max_pairs: break
    return pairs
# Example run orchestration. Start with one model/language/seed in pilot mode.
def sha256_path(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

def save_model_info(name,model_id,model,tok):
    info=dict(name=name,model_id=model_id,revision=getattr(model.config,"_commit_hash",None),
        n_params=sum(p.numel() for p in model.parameters()),n_layers=len(get_layers(model)),
        torch=torch.__version__,device=DEVICE,dtype=str(DTYPE),
        component_levels_sha256=sha256_path(levels_out),examples_sha256=sha256_path(examples_out),
        labels_sha256=sha256_path(labels_out))
    return info

# Fill these only after completing manifest validation and resource planning.
RUN_MODELS=args.models
RUN_LANGS=args.languages
RUN_SEEDS=args.seeds
RUN_SPLIT="pilot" if MODE=="pilot" else "test"
def append_gzip(rows,path):
 if rows: pd.DataFrame(rows).to_csv(path,mode="a",header=not path.exists(),index=False,compression="gzip")
def save_json(path,obj):
 tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(obj,indent=2,default=str)); tmp.replace(path)
def csv_item_ids(path):
 if not path.exists(): return set()
 try:
  return set(pd.read_csv(path,usecols=["item_id"])["item_id"].dropna().astype(str))
 except (pd.errors.EmptyDataError,ValueError):
  return set()

def csv_row_count(path):
 if not path.exists(): return 0
 try: return len(pd.read_csv(path))
 except pd.errors.EmptyDataError: return 0

for model_name in RUN_MODELS:
 model_id=MODELS[model_name]
 pending=[]
 for lang in RUN_LANGS:
  for seed in RUN_SEEDS:
   rd=OUT_DIR/model_name/lang/f"seed_{seed}"
   info_path=rd/"run_info.json"
   run_files=[rd/name for name in ("behavior.csv","run_info.json","denoising.csv.gz","noising.csv.gz","placebo.csv.gz")]
   existing=any(path.exists() for path in run_files)
   if existing and not args.resume:
    raise FileExistsError(f"Existing output {rd}; rerun with --resume to continue saved work, or choose a new --run-id.")
   previous={}
   if info_path.exists():
    try:
     previous=json.loads(info_path.read_text())
    except Exception:
     previous={}
   if previous.get("status")=="complete" and args.resume:
    print(f"Already complete; skipping {model_name}/{lang}/seed_{seed}")
    continue
   pending.append((lang,seed))
 if not pending:
  print(f"All selected runs already complete for {model_name}; skipping model load")
  continue
 tokenizer,model=load_model(model_id)
 for lang,seed in pending:
   conditions=build_conditions(levels,examples,lang,RUN_SPLIT,seed)
   if conditions.empty:
    print("No examples",model_name,lang,RUN_SPLIT)
    continue
   run_dir=OUT_DIR/model_name/lang/f"seed_{seed}"
   run_dir.mkdir(parents=True,exist_ok=True)
   behavior_path=run_dir/"behavior.csv"
   info_path=run_dir/"run_info.json"
   if behavior_path.exists():
    behavior=pd.read_csv(behavior_path)
    if len(behavior)!=len(conditions):
     raise RuntimeError(f"Saved behavior rows ({len(behavior)}) do not match regenerated conditions ({len(conditions)}): {behavior_path}. Use a new --run-id if the inputs changed.")
    print(f"Reusing {len(behavior)} saved behavior rows for {model_name}/{lang}/seed_{seed}")
   else:
    behavior=score_conditions(model,tokenizer,conditions,lang)
    behavior["model"]=model_name
    behavior["seed"]=seed
    behavior.to_csv(behavior_path,index=False)

   label_ids=label_first_ids(tokenizer,lang,conditions.iloc[0].prompt)
   pairs=candidate_patch_pairs(conditions,levels,tokenizer,lang,seed,CFG["max_patch_pairs_per_ordered_frame_pair"])
   den_path=run_dir/"denoising.csv.gz"
   noi_path=run_dir/"noising.csv.gz"
   plc_path=run_dir/"placebo.csv.gz"

   if info_path.exists():
    info=json.loads(info_path.read_text())
   else:
    info=save_model_info(model_name,model_id,model,tokenizer)
   info.update(lang=lang,seed=seed,mode=MODE,split=RUN_SPLIT,
               n_behavior_items=len(behavior),n_behavior_correct=int(behavior.correct.sum()),
               candidate_patch_pairs=len(pairs),python=platform.python_version(),status="running")
   completed_before=int(info.get("completed_candidate_pairs",0))
   den_ids=csv_item_ids(den_path)
   noi_ids=csv_item_ids(noi_path)
   completed_pair_ids=den_ids & noi_ids
   n_patch_pairs=len(completed_pair_ids)
   # Recover exactness from already persisted rows, so a restart retains earlier checks.
   max_deviation=None
   if den_path.exists():
    try:
     prior_den=pd.read_csv(den_path)
     prior_all=prior_den[prior_den.group=="all_test"]
     if not prior_all.empty:
      deviations=prior_all.groupby("item_id").effect.apply(lambda x: float(np.nanmax(np.abs(x.to_numpy()-1))))
      max_deviation=float(deviations.max())
    except (pd.errors.EmptyDataError,KeyError):
     pass
   placebo_rows_n=csv_row_count(plc_path)
   info.update(completed_candidate_pairs=completed_before,n_patch_pairs=n_patch_pairs,
               placebo_item_rows=placebo_rows_n,all_test_max_deviation=max_deviation)
   save_json(info_path,info)

   for pi,(A,B) in enumerate(tqdm(pairs,desc=f"patch {model_name}/{lang}/s{seed}"),1):
    key=f"{A.item_id}||{B.item_id}"
    # Progress metadata handles pairs with no retained patch result; paired CSV IDs
    # also catch a result flushed just before an interruption updated run_info.json.
    if pi<=completed_before or key in completed_pair_ids:
     if pi>completed_before:
      completed_before=pi
      info.update(completed_candidate_pairs=completed_before)
      save_json(info_path,info)
     continue
    candidates=conditions[(conditions.frame_id==B.frame_id)&(conditions.level_id==B.level_id)&(conditions.subset_mask==B.subset_mask)&(conditions.scenario_id!=B.scenario_id)]
    B2=None
    for _,cand in candidates.iterrows():
     eb=encode_patch_prompt(tokenizer,B.component_texts,lang)
     e2=encode_patch_prompt(tokenizer,cand.component_texts,lang)
     if eb is not None and e2 is not None and same_outside(eb,e2):
      B2=cand
      break
    result=patch_pair(model,tokenizer,A,B,label_ids,lang)
    if result is not None:
     D,N,meta=result
     def rows_for(curves):
      return [dict(item_id=key,frame_pair=meta["frame_pair"],model=model_name,
                   lang=lang,seed=seed,level_id=meta["level_id"],k=meta["k"],
                   group=g,layer=i,effect=float(v))
              for g,curve in curves.items() for i,v in enumerate(curve)]
     append_gzip(rows_for(D),den_path)
     append_gzip(rows_for(N),noi_path)
     completed_pair_ids.add(key)
     pair_deviation=float(np.nanmax(np.abs(D["all_test"]-1)))
     max_deviation=pair_deviation if max_deviation is None else max(max_deviation,pair_deviation)
     if B2 is not None:
      plc=placebo_same_frame(model,tokenizer,B,B2,label_ids,A.frame_id,B.frame_id,lang,meta["yA"],meta["yB"])
      if plc is not None:
       pr=rows_for(plc)
       append_gzip(pr,plc_path)
       placebo_rows_n+=len(pr)
    completed_before=pi
    info.update(completed_candidate_pairs=completed_before,n_patch_pairs=len(completed_pair_ids),
                placebo_item_rows=placebo_rows_n,all_test_max_deviation=max_deviation)
    save_json(info_path,info)
   info.update(status="complete",completed_candidate_pairs=len(pairs),
               n_patch_pairs=len(completed_pair_ids),placebo_item_rows=placebo_rows_n,
               all_test_max_deviation=max_deviation)
   save_json(info_path,info)
   save_json(run_dir/"sanity.json",dict(all_test_max_deviation=max_deviation,
       matched_patch_pairs=len(completed_pair_ids),candidate_patch_pairs=len(pairs),
       placebo_item_rows=placebo_rows_n))
 del model
 gc.collect()
 if torch.cuda.is_available(): torch.cuda.empty_cache()
print("Raw results:",OUT_DIR)
# Aggregate evaluation tables and scenario-cluster bootstrap intervals.
beh_files=list(OUT_DIR.rglob("behavior.csv"))
if beh_files:
 b=pd.concat([pd.read_csv(p) for p in beh_files],ignore_index=True)
 b.groupby(["model","lang","level_id","k","split"]).agg(accuracy=("correct","mean"),mean_margin=("margin","mean"),n_items=("correct","size")).reset_index().to_csv(EVAL_DIR/"behavior_summary.csv",index=False)
 def acc_ci(g,B=CFG["n_boot"],seed=0):
  rng=np.random.default_rng(seed); cs=np.asarray(g.scenario_id.unique()); by={x:g.loc[g.scenario_id==x,"correct"].to_numpy() for x in cs}
  vals=[np.concatenate([by[x] for x in rng.choice(cs,len(cs),replace=True)]).mean() for _ in range(B)]
  return pd.Series(dict(accuracy=g.correct.mean(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),n_items=len(g),n_scenarios=len(cs)))
 b.groupby(["model","lang","level_id","k"],group_keys=False).apply(acc_ci).reset_index().to_csv(EVAL_DIR/"behavior_cluster_bootstrap_ci.csv",index=False)
 b[b.k==1].groupby(["model","lang","level_id","component_ids"]).correct.agg(accuracy="mean",n_items="size").reset_index().to_csv(EVAL_DIR/"singleton_summary.csv",index=False)
for measure in ("denoising","noising","placebo"):
 paths=list(OUT_DIR.rglob(measure+".csv.gz"))
 if paths:
  d=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True)
  d=d.drop_duplicates(["item_id","model","lang","seed","level_id","k","group","layer"],keep="last")
  d.groupby(["model","lang","level_id","k","group","layer"]).effect.agg(mean_effect="mean",std_effect="std",n="count").reset_index().to_csv(EVAL_DIR/f"{measure}_curve_summary.csv",index=False)
print("Evaluation summaries:",EVAL_DIR)
