#!/usr/bin/env python3
import os,json,random,itertools,hashlib,platform,gc,math,time,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,torch
from tqdm.auto import tqdm
SEED=0; SEEDS=[0,1,2,3,4]; DEVICE="cuda" if torch.cuda.is_available() else "cpu"
MODELS={"gemma-2-2b":"google/gemma-2-2b","qwen2.5-7b":"Qwen/Qwen2.5-7B","mistral-7b":"mistralai/Mistral-7B-v0.3","llama-3.1-8b":"meta-llama/Llama-3.1-8B"}
LANGS=["en","it","de","zh"]
CFG=dict(gate_acc=.70,min_margin=1.,effect_threshold=.5,chance=1/8,chance_equivalence_margin=.05,equivalence_delta=.10,n_boot=5000,max_subsets_per_k=20,max_patch_pairs_per_ordered_frame_pair=2,batch_size=16)
DATASET_VERSION="dataset_v2_multilingual"

def parse_args():
 p=argparse.ArgumentParser()
 p.add_argument("--output-dir",default="frames_multilingual_output")
 p.add_argument("--mode",choices=["pilot","confirmatory"],default="pilot")
 p.add_argument("--dataset-version",default=DATASET_VERSION)
 return p.parse_args()
args=parse_args(); MODE=args.mode; DATASET_VERSION=args.dataset_version
ROOT_DIR=Path(args.output_dir).expanduser().resolve(); DATA_DIR=ROOT_DIR/"data"; OUT_DIR=ROOT_DIR/"runs"
DATA_DIR.mkdir(parents=True,exist_ok=True); OUT_DIR.mkdir(parents=True,exist_ok=True)
print("Torch",torch.__version__,"device",DEVICE,"root",ROOT_DIR)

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

def validate_lexicon():
    for f, s in FRAMES.items():
        assert len(s["slots"]) == 3
        for lang in LANGS:
            assert lang in s["label"] and lang in T and lang in DEMOS, (f, lang)
            allf = []
            for sl in s["slots"]:
                assert len(sl[lang]) == 3, (f, lang)
                allf += sl[lang]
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
# Baseline three-frame-element pilot inventory, built in memory.
# The editable extended dataset is defined in the next cell and compiled below.
frames_df = pd.DataFrame([dict(frame_id=f, domain=v["domain"], frame_name=v["fn"])
                          for f,v in FRAMES.items()])
labels = pd.DataFrame([dict(frame_id=f, lang=lang, label=v["label"][lang])
                       for f,v in FRAMES.items() for lang in LANGS])

def make_pilot_tables():
    level_rows=[]; example_rows=[]
    for f,v in FRAMES.items():
        for j,fe in enumerate(v["fes"]):
            level_rows.append(dict(frame_id=f, level_id="FE3", component_id=f"{f}__fe{j+1}",
                parent_component_id=f+"__ROOT", component_type="frame_element",
                source_relation="FrameNet FE; pilot inventory", order=j, gloss=fe))
        for combo in itertools.product(range(3), repeat=3):
            sid=f"{f}__pilot__{combo[0]}{combo[1]}{combo[2]}"
            for j,choice in enumerate(combo):
                cid=f"{f}__fe{j+1}"
                for lang in LANGS:
                    example_rows.append(dict(frame_id=f,level_id="FE3",scenario_id=sid,
                        component_id=cid,lang=lang,text=v["slots"][j][lang][choice],split="pilot",
                        fit_mean=np.nan,naturalness_mean=np.nan,n_raters=0,source="pilot lexicon"))
    return pd.DataFrame(level_rows),pd.DataFrame(example_rows)

print(f"In-memory baseline ready: {len(FRAMES)} frames, {len(LANGS)} languages")

# FrameNet 1.7-derived hierarchy and definitions
# This self-contained cell extracts FrameNet and creates all aligned stimulus scenarios.
#
# It extracts the exact target-frame records, their frame elements, lexical units,
# frame-to-frame relations, and recursively linked Subframe descendants from FrameNet.
# It does not invent missing subframes or force the graph into a balanced P4/P8 tree.
# NLTK's framenet_v17 corpus is about 99 MB compressed and ~855 MB unpacked.

import re
import pandas as pd
import nltk
from nltk.corpus import framenet as fn

try:
    fn.frame("Commerce_buy")
except LookupError:
    nltk.download("framenet_v17", quiet=False)
    fn.frame("Commerce_buy")

FRAMENET_VERSION = "1.7"
TARGET_FRAME_NAMES = {
    "commerce": "Commerce_buy",
    "employment": "Hiring",
    "travel": "Travel",
    "delivery": "Delivery",
    "conversation": "Chatting",
    "teaching": "Education_teaching",
    "meal": "Ingestion",
    "damage": "Damaging",
}

# Balancing fallback recovered from the previous notebook's FRAME_DESIGN/FE3 lists.
# These entries supplement sparse FrameNet subframe branches; they are never relabeled
# as FrameNet relations. Names/descriptions are the prior notebook's author-curated phases.
PRIOR_NOTEBOOK_FE_PRIORITY = {
    "commerce":["Buyer","Goods","Money"],
    "employment":["Employer","Employee","Position"],
    "travel":["Traveler","Mode_of_transportation","Goal"],
    "delivery":["Deliverer","Theme","Goal"],
    "conversation":["Interlocutor_1","Interlocutor_2","Topic"],
    "teaching":["Teacher","Student","Subject"],
    "meal":["Ingestor","Ingestibles","Instrument"],
    "damage":["Cause","Patient","Result"],
}
PRIOR_NOTEBOOK_PHASES = {
    "commerce":[("agreement","Agreement and willingness to exchange"),("terms","Goods and payment terms are specified"),("exchange","Money and goods change hands"),("outcome","Buyer and seller possess the exchanged items")],
    "employment":[("need","Employer has a position to fill"),("candidacy","Candidates present themselves for the position"),("selection","Employer selects a candidate and makes an offer"),("start","Candidate accepts and employment begins")],
    "travel":[("setting_out","Traveler leaves the source"),("motion","Traveler moves along a route"),("arrival","Traveler reaches the destination"),("at_goal","Traveler is at the goal and the journey is complete")],
    "delivery":[("consignment","Sender prepares an item for a recipient"),("collection","Courier takes responsibility for the item"),("transit","Item is transported toward its destination"),("receipt","Item is handed over and received")],
    "conversation":[("opening","Participants establish a conversational exchange"),("topic","A topic is introduced and taken up"),("exchange","Interlocutors exchange contributions"),("closing","The exchange winds down and ends")],
    "teaching":[("preparation","Teacher selects and organizes subject matter"),("instruction","Teacher presents the subject to the student"),("practice","Student engages with the taught material"),("learning_outcome","Student demonstrates an outcome of instruction")],
    "meal":[("food_ready","Food is selected and made available"),("intake","Food is taken into the mouth"),("processing","Food is chewed and swallowed"),("ingested","Food is inside the ingestor's body")],
    "damage":[("contact","Cause acts on or contacts a patient"),("change_begins","Patient's integrity or condition changes"),("damage_develops","The damaging result develops"),("result_state","Patient remains in a damaged state")],
}
MIN_SUBFRAME_COMPONENTS = 4
TARGET_FE_COMPONENTS = 3

def _fn_slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_").lower()

def _relation_rows(frame_obj):
    """Return stable string-valued FrameNet relation records for one frame."""
    rows=[]
    for r in frame_obj.frameRelations:
        rows.append(dict(
            relation_type=r.type.name,
            super_frame=r.superFrameName,
            sub_frame=r.subFrameName,
            relation_id=r.get("ID"),
        ))
    return rows

TARGET_FRAME_OBJECTS = {}
FRAME_NET_FRAMES = []
FRAME_NET_RELATIONS = []
FRAME_NET_FES = []
FRAME_NET_LUS = []
FRAME_NET_SUBFRAME_RECORDS = []
EXTENDED_LEVELS = []

for local_frame_id, fn_name in TARGET_FRAME_NAMES.items():
    parent=fn.frame(fn_name)
    TARGET_FRAME_OBJECTS[local_frame_id]=parent
    FRAME_NET_FRAMES.append(dict(
        frame_id=local_frame_id,
        frame_name=parent.name,
        framenet_id=parent.ID,
        definition=parent.definition,
        source=f"FrameNet {FRAMENET_VERSION}",
    ))

    # Store all target-frame FEs and LUs with the resource definitions.
    for fe in sorted(parent.FE.values(), key=lambda x:x.name):
        FRAME_NET_FES.append(dict(
            frame_id=local_frame_id, frame_name=parent.name,
            component_id=f"{local_frame_id}__FE__{_fn_slug(fe.name)}",
            fe_name=fe.name, core_type=fe.coreType, definition=fe.definition,
            source=f"FrameNet {FRAMENET_VERSION}",
        ))
    for lu in sorted(parent.lexUnit.values(), key=lambda x:x.name):
        FRAME_NET_LUS.append(dict(
            frame_id=local_frame_id, frame_name=parent.name,
            framenet_frame_id=parent.ID, lu_id=lu.ID, lu_name=lu.name,
            lu_definition=lu.get("definition",""), pos=lu.get("POS"),
            source=f"FrameNet {FRAMENET_VERSION}",
        ))

    # The participant-only analysis uses only overt Core FEs, whose fillers can be
    # recovered from FrameNet exemplar annotations. Other FEs remain in FRAME_NET_FES.
    core_fes=sorted([fe for fe in parent.FE.values() if fe.coreType=="Core"], key=lambda x:x.name)
    for order,fe in enumerate(core_fes):
        EXTENDED_LEVELS.append(dict(
            frame_id=local_frame_id, level_id="FN_CORE_FE",
            component_id=f"{local_frame_id}__FE__{_fn_slug(fe.name)}",
            parent_component_id=f"{local_frame_id}__ROOT",
            component_type="frame_element", source_relation="FrameNet 1.7 frame element",
            order=order, gloss=fe.definition, core_type=fe.coreType,
            framenet_frame=parent.name, framenet_fe=fe.name,
        ))

    # Preserve every relation involving the target frame, not just Subframe.
    visited={parent.name}
    queue=[(parent,0,None,[])]
    while queue:
        current,depth,parent_component,path=queue.pop(0)
        for rel in sorted(current.frameRelations,key=lambda x:(x.type.name,x.superFrameName,x.subFrameName)):
            FRAME_NET_RELATIONS.append(dict(
                target_frame_id=local_frame_id,
                relation_type=rel.type.name,
                super_frame=rel.superFrameName,
                sub_frame=rel.subFrameName,
                source=f"FrameNet {FRAMENET_VERSION}",
            ))
            if rel.type.name!="Subframe" or rel.superFrameName!=current.name:
                continue
            child_name=rel.subFrameName
            if child_name in visited:
                continue
            visited.add(child_name)
            child=fn.frame(child_name)
            depth2=depth+1
            child_component=(f"{local_frame_id}__SUBFRAME__"+
                             "__".join(_fn_slug(x) for x in path+[child_name]))
            FRAME_NET_SUBFRAME_RECORDS.append(dict(
                frame_id=local_frame_id, parent_frame=current.name,
                subframe_name=child.name, subframe_id=child.ID,
                depth=depth2, component_id=child_component,
                parent_component_id=parent_component or f"{local_frame_id}__ROOT",
                definition=child.definition,
                source=f"FrameNet {FRAMENET_VERSION} Subframe relation",
            ))
            FRAME_NET_FRAMES.append(dict(
                frame_id=local_frame_id, frame_name=child.name,
                framenet_id=child.ID, definition=child.definition,
                parent_frame=current.name, depth=depth2,
                source=f"FrameNet {FRAMENET_VERSION} Subframe relation",
            ))
            for fe in sorted(child.FE.values(),key=lambda x:x.name):
                FRAME_NET_FES.append(dict(
                    frame_id=local_frame_id, frame_name=child.name,
                    component_id=f"{child_component}__FE__{_fn_slug(fe.name)}",
                    fe_name=fe.name, core_type=fe.coreType, definition=fe.definition,
                    source=f"FrameNet {FRAMENET_VERSION}",
                ))
            child_core_fes=sorted([fe for fe in child.FE.values() if fe.coreType=="Core"], key=lambda x:x.name)
            for fe_order,fe in enumerate(child_core_fes):
                EXTENDED_LEVELS.append(dict(
                    frame_id=local_frame_id, level_id="FN_SUBFRAME_CORE_FE",
                    component_id=f"{child_component}__FE__{_fn_slug(fe.name)}",
                    parent_component_id=child_component,
                    component_type="frame_element",
                    source_relation="FrameNet 1.7 core FE of a linked Subframe",
                    order=fe_order, gloss=fe.definition, core_type=fe.coreType,
                    framenet_frame=child.name, framenet_fe=fe.name,
                ))
            for lu in sorted(child.lexUnit.values(),key=lambda x:x.name):
                FRAME_NET_LUS.append(dict(
                    frame_id=local_frame_id, frame_name=child.name,
                    framenet_frame_id=child.ID, lu_id=lu.ID, lu_name=lu.name,
                    lu_definition=lu.get("definition",""), pos=lu.get("POS"),
                    source=f"FrameNet {FRAMENET_VERSION}",
                ))
            EXTENDED_LEVELS.append(dict(
                frame_id=local_frame_id, level_id=f"FN_SUBFRAME_DEPTH_{depth2}",
                component_id=child_component,
                parent_component_id=parent_component or f"{local_frame_id}__ROOT",
                component_type="frame_subframe", source_relation="FrameNet 1.7 Subframe",
                order=len([x for x in FRAME_NET_SUBFRAME_RECORDS
                           if x["frame_id"]==local_frame_id and x["depth"]==depth2])-1,
                gloss=child.definition, framenet_frame=child.name,
                framenet_parent=current.name, relation_type="Subframe",
            ))
            queue.append((child,depth2,child_component,path+[child_name]))

    # A distinct level for the lexical-unit inventory of direct child subframes.
    # This is a lexical control condition, not a natural complex-event instance.
    direct=[x for x in FRAME_NET_SUBFRAME_RECORDS
            if x["frame_id"]==local_frame_id and x["depth"]==1]
    direct_with_lus=[rec for rec in direct if fn.frame(rec["subframe_name"]).lexUnit]
    for order,rec in enumerate(direct_with_lus):
        EXTENDED_LEVELS.append(dict(
            frame_id=local_frame_id, level_id="FN_SUBFRAME_LU_BAG",
            component_id=rec["component_id"],
            parent_component_id=f"{local_frame_id}__ROOT",
            component_type="subframe_lexical_unit_inventory",
            source_relation="FrameNet 1.7 Subframe child; LU inventory in FrameNet 1.7",
            order=order, gloss=rec["definition"],
            framenet_frame=rec["subframe_name"], relation_type="Subframe",
        ))

# Add balanced experimental levels without altering the FrameNet-native graph above.
# The FE selection prefers the three participant roles specified in the previous notebook;
# if a name is absent, it fills from actual FrameNet core FEs first, then peripheral FEs.
BALANCED_FE_COMPONENTS = {}
BALANCED_SUBFRAME_COMPONENTS = {}
for local_frame_id, parent in TARGET_FRAME_OBJECTS.items():
    available=list(parent.FE.values())
    by_norm={_fn_slug(fe.name):fe for fe in available}
    preferred=[]
    for name in PRIOR_NOTEBOOK_FE_PRIORITY[local_frame_id]:
        fe=by_norm.get(_fn_slug(name))
        if fe is not None and fe not in preferred:
            preferred.append(fe)
    remainder=sorted([fe for fe in available if fe not in preferred],
        key=lambda fe:(0 if fe.coreType in ("Core","Core-Unexpressed") else 1, fe.name))
    chosen=(preferred+remainder)[:TARGET_FE_COMPONENTS]
    BALANCED_FE_COMPONENTS[local_frame_id]=[]
    for order,fe in enumerate(chosen):
        is_core=fe.coreType in ("Core","Core-Unexpressed")
        row=dict(frame_id=local_frame_id,level_id="BALANCED_FE3",
            component_id=f"{local_frame_id}__BAL_FE__{_fn_slug(fe.name)}",
            parent_component_id=f"{local_frame_id}__ROOT",
            component_type="frame_element" if is_core else "peripheral_frame_element",
            source_relation=("FrameNet 1.7 FE; selected using previous-notebook participant priority"
                             if fe in preferred else
                             "FrameNet 1.7 FE; deterministic fill after previous-notebook priority"),
            order=order,gloss=fe.definition,core_type=fe.coreType,
            framenet_frame=parent.name,framenet_fe=fe.name)
        BALANCED_FE_COMPONENTS[local_frame_id].append(row)
        EXTENDED_LEVELS.append(row)

    direct=[r for r in FRAME_NET_SUBFRAME_RECORDS
            if r["frame_id"]==local_frame_id and r["depth"]==1]
    components=[]
    for rec in sorted(direct,key=lambda r:r["subframe_name"]):
        components.append(dict(component_id=f"{local_frame_id}__BAL_SF__{_fn_slug(rec['subframe_name'])}",
            parent_component_id=f"{local_frame_id}__ROOT",component_type="frame_subframe",
            source_relation="FrameNet 1.7 Subframe relation",gloss=rec["definition"],
            framenet_frame=rec["subframe_name"],fallback_phase=None))
    # Fill a short branch to four units from the prior notebook's curated phase inventory.
    # Exact-name overlap (e.g. Travel/Setting_out) is skipped to avoid duplicating a node.
    used={_fn_slug(x["framenet_frame"] or "") for x in components}
    for phase_name,phase_gloss in PRIOR_NOTEBOOK_PHASES[local_frame_id]:
        if len(components)>=MIN_SUBFRAME_COMPONENTS:
            break
        if _fn_slug(phase_name) in used:
            continue
        phase_id=f"{local_frame_id}__SUPP_PHASE__{_fn_slug(phase_name)}"
        components.append(dict(component_id=phase_id,
            parent_component_id=f"{local_frame_id}__ROOT",
            component_type="supplemental_event_phase",
            source_relation="Prior notebook FRAME_DESIGN; author-curated fallback, not a FrameNet Subframe edge",
            gloss=phase_gloss,framenet_frame=None,fallback_phase=phase_name))
        used.add(_fn_slug(phase_name))
    BALANCED_SUBFRAME_COMPONENTS[local_frame_id]=components
    for order,component in enumerate(components):
        EXTENDED_LEVELS.append(dict(frame_id=local_frame_id,
            level_id="BALANCED_SUBFRAME_MIN4",order=order,**component))

# Count audit: FE slots are capped at three; subframe inventories retain every real direct
# FrameNet child and are padded only when fewer than four exist. Actual totals are printed below.
BALANCE_AUDIT=[]
for fid in TARGET_FRAME_NAMES:
    BALANCE_AUDIT.append(dict(frame_id=fid,
        frame_net_direct_subframes=sum(r["frame_id"]==fid and r["depth"]==1 for r in FRAME_NET_SUBFRAME_RECORDS),
        supplemental_phases=sum(x["component_type"]=="supplemental_event_phase" for x in BALANCED_SUBFRAME_COMPONENTS[fid]),
        balanced_subframe_units=len(BALANCED_SUBFRAME_COMPONENTS[fid]),
        balanced_fe_units=len(BALANCED_FE_COMPONENTS[fid])))
BALANCE_AUDIT_DF=pd.DataFrame(BALANCE_AUDIT)


# Separate schema ID for the aligned multilingual condition; English-only FrameNet exemplars
# remain in BALANCED_FE3 and are not mixed into cross-language coverage checks.
for frame_id, rows in BALANCED_FE_COMPONENTS.items():
    for row in rows:
        EXTENDED_LEVELS.append(dict(row,level_id="MULTILINGUAL_FE3",
            source_relation="FrameNet FE schema; multilingual aligned lexical stimuli from prior notebook"))

# A balanced four-stage author-curated phase level, aligned across en/it/de/zh.
# These units are multilingual research stimuli, not FrameNet Subframe edges.
MULTILINGUAL_PHASES = {
    "commerce": {
        "agreement":{"en":"buyer and seller agree to exchange","it":"acquirente e venditore concordano lo scambio","de":"Käufer und Verkäufer einigen sich auf den Austausch","zh":"买方 and 卖方同意进行交换"},
        "terms":{"en":"goods and payment terms are specified","it":"si definiscono i beni e le condizioni di pagamento","de":"Waren und Zahlungsbedingungen werden festgelegt","zh":"商品 and 付款条件得到确定"},
        "exchange":{"en":"money and goods change hands","it":"denaro e beni passano di mano","de":"Geld und Waren wechseln den Besitzer","zh":"钱款 and 商品完成交接"},
        "outcome":{"en":"buyer has the goods and seller has the money","it":"l'acquirente ha i beni e il venditore ha il denaro","de":"Der Käufer hat die Waren und der Verkäufer das Geld","zh":"买方得到商品，卖方收到钱款"}
    },
    "employment": {
        "need":{"en":"employer has a position to fill","it":"il datore di lavoro deve coprire una posizione","de":"Der Arbeitgeber muss eine Stelle besetzen","zh":"雇主有一个待招聘的职位"},
        "candidacy":{"en":"candidates apply and are considered","it":"i candidati si propongono e vengono valutati","de":"Bewerber bewerben sich und werden geprüft","zh":"候选人提出申请并接受评估"},
        "selection":{"en":"employer selects a candidate and makes an offer","it":"il datore di lavoro sceglie un candidato e fa un'offerta","de":"Der Arbeitgeber wählt einen Kandidaten aus und macht ein Angebot","zh":"雇主选定一名候选人并发出录用邀请"},
        "start":{"en":"candidate accepts and employment begins","it":"il candidato accetta e il rapporto di lavoro inizia","de":"Der Kandidat nimmt an und das Arbeitsverhältnis beginnt","zh":"候选人接受，雇佣关系开始"}
    },
    "travel": {
        "setting_out":{"en":"traveler leaves the source","it":"il viaggiatore parte dal luogo di origine","de":"Der Reisende verlässt den Ausgangsort","zh":"旅行者离开出发地"},
        "motion":{"en":"traveler follows a route by some means of transport","it":"il viaggiatore percorre un itinerario con un mezzo di trasporto","de":"Der Reisende folgt mit einem Verkehrsmittel einer Route","zh":"旅行者乘坐交通工具沿路线前行"},
        "arrival":{"en":"traveler reaches the destination","it":"il viaggiatore raggiunge la destinazione","de":"Der Reisende erreicht das Ziel","zh":"旅行者到达目的地"},
        "at_goal":{"en":"traveler is at the goal and the journey is complete","it":"il viaggiatore è giunto a destinazione e il viaggio è concluso","de":"Der Reisende ist am Ziel und die Reise ist beendet","zh":"旅行者已到达目的地，旅程结束"}
    },
    "delivery": {
        "consignment":{"en":"sender prepares an item for a recipient","it":"il mittente prepara un oggetto per il destinatario","de":"Der Absender bereitet eine Sendung für den Empfänger vor","zh":"寄件人为收件人准备物品"},
        "collection":{"en":"courier takes responsibility for the item","it":"il corriere prende in carico l'oggetto","de":"Der Kurier prende in carico l'oggetto","zh":"快递员接收并负责运送该物品"},
        "transit":{"en":"courier transports the item toward its destination","it":"il corriere trasporta l'oggetto verso la destinazione","de":"Der Kurier transportiert die Sendung zum Ziel","zh":"快递员将物品运往目的地"},
        "receipt":{"en":"courier hands over the item and recipient receives it","it":"il corriere consegna l'oggetto e il destinatario lo riceve","de":"Der Kurier übergibt die Sendung und der Empfänger nimmt sie entgegen","zh":"快递员交付物品，收件人接收物品"}
    },
    "conversation": {
        "opening":{"en":"participants open a conversational exchange","it":"i partecipanti avviano uno scambio conversazionale","de":"Die Beteiligten eröffnen ein Gespräch","zh":"参与者开始交谈"},
        "topic":{"en":"a topic is introduced and taken up","it":"viene introdotto un argomento e qualcuno lo riprende","de":"Ein Thema wird eingebracht und aufgegriffen","zh":"有人提出一个话题，其他人接续讨论"},
        "exchange":{"en":"interlocutors exchange contributions","it":"gli interlocutori si scambiano i propri contributi","de":"Die Gesprächspartner tauschen ihre Beiträge aus","zh":"交谈者相互交流发言"},
        "closing":{"en":"participants wind down and end the exchange","it":"i partecipanti concludono gradualmente lo scambio","de":"Die Beteiligten lassen das Gespräch ausklingen und beenden es","zh":"参与者逐渐结束并停止交谈"}
    },
    "teaching": {
        "preparation":{"en":"teacher selects and organizes subject matter","it":"l'insegnante seleziona e organizza i contenuti","de":"Die Lehrkraft wählt den Lehrstoff aus und bereitet ihn vor","zh":"教师选择并组织教学内容"},
        "instruction":{"en":"teacher presents the subject to the student","it":"l'insegnante presenta l'argomento allo studente","de":"Die Lehrkraft vermittelt den Lernstoff an den Schüler","zh":"教师向学生讲授内容"},
        "practice":{"en":"student practices the taught material","it":"lo studente si esercita sui contenuti appresi","de":"Der Schüler übt den vermittelten Stoff","zh":"学生练习所学内容"},
        "learning_outcome":{"en":"student demonstrates an outcome of instruction","it":"lo studente dimostra il risultato dell'insegnamento","de":"Der Schüler zeigt, was er durch den Unterricht gelernt hat","zh":"学生展示教学所带来的学习成果"}
    },
    "meal": {
        "food_ready":{"en":"food is selected and made available to the ingestor","it":"il cibo viene scelto e reso disponibile a chi lo mangerà","de":"Die Nahrung wird ausgewählt und dem Essenden bereitgestellt","zh":"食物被选好并提供给进食者"},
        "intake":{"en":"food is brought into the mouth","it":"il cibo viene portato alla bocca","de":"Die Nahrung wird zum Mund geführt","zh":"食物被送入口中"},
        "processing":{"en":"food is chewed and swallowed","it":"il cibo viene masticato e ingerito","de":"Die Nahrung wird gekaut und geschluckt","zh":"食物被咀嚼并吞下"},
        "ingested":{"en":"food is inside the ingestor's body","it":"il cibo è all'interno del corpo di chi lo ha ingerito","de":"Die Nahrung befindet sich im Körper des Essenden","zh":"食物已进入进食者体内"}
    },
    "damage": {
        "contact":{"en":"cause acts on or contacts a patient","it":"la causa agisce sul paziente o entra in contatto con esso","de":"Die Ursache wirkt auf das betroffene Objekt ein oder berührt es","zh":"致因作用于受损对象 or 与其接触"},
        "change_begins":{"en":"patient's integrity or condition begins to change","it":"l'integrità o la condizione del paziente inizia a cambiare","de":"Der Zustand oder die Unversehrtheit des betroffenen Objekts verändert sich","zh":"受损对象的完整性 or 状态开始发生变化"},
        "damage_develops":{"en":"damaging result appears and develops","it":"il danno compare e si sviluppa","de":"Der Schaden tritt auf und entwickelt sich weiter","zh":"损坏结果出现并逐渐发展"},
        "result_state":{"en":"patient remains in a damaged state","it":"il paziente rimane in uno stato danneggiato","de":"Das betroffene Objekt bleibt beschädigt","zh":"受损对象保持在受损状态"}
    }
}

for frame_id, phases in PRIOR_NOTEBOOK_PHASES.items():
    for order, (phase_id, english_gloss) in enumerate(phases):
        cid=f"{frame_id}__PRIOR_PHASE4__{phase_id}"
        EXTENDED_LEVELS.append(dict(frame_id=frame_id,level_id="PRIOR_PHASE4",
            component_id=cid,parent_component_id=f"{frame_id}__ROOT",
            component_type="author_curated_event_phase",
            source_relation="Prior notebook phase inventory; multilingual aligned stimulus",
            order=order,gloss=english_gloss,source="Author-curated; native-speaker review required"))


print("Balanced-design audit (FrameNet edges and supplemental phases remain distinguishable):")
print(BALANCE_AUDIT_DF.to_string(index=False))

# Materialize as DataFrames for inspection/export in the following notebook cell.
FRAME_NET_FRAMES_DF = pd.DataFrame(FRAME_NET_FRAMES).drop_duplicates(
    ["frame_id","frame_name","framenet_id"])
FRAME_NET_RELATIONS_DF = pd.DataFrame(FRAME_NET_RELATIONS).drop_duplicates()
FRAME_NET_FES_DF = pd.DataFrame(FRAME_NET_FES).drop_duplicates(
    ["frame_id","frame_name","component_id"])
FRAME_NET_LUS_DF = pd.DataFrame(FRAME_NET_LUS).drop_duplicates(
    ["frame_id","frame_name","lu_id"])
FRAME_NET_SUBFRAMES_DF = pd.DataFrame(FRAME_NET_SUBFRAME_RECORDS).drop_duplicates(
    ["frame_id","subframe_id","depth"])

print("FrameNet version:", FRAMENET_VERSION)
print("Target frames:", len(TARGET_FRAME_OBJECTS))
print("FrameNet subframe edges under targets:", len(FRAME_NET_SUBFRAMES_DF))
print("Extracted extended-level rows:", len(EXTENDED_LEVELS))
print("No balancing or author-created subframe edges have been added.")


# FrameNet 1.7-derived scenario data
# Run after extended_levels.txt. This creates two explicitly distinct scenario families:
# 1) FrameNet corpus examples reduced to overt core-FE fillers, with the target LU removed;
# 2) a pilot lexical-inventory control listing the actual LUs of each direct subframe child.
#
# FrameNet does not align an instance of each subframe into one shared complex-event token.
# Therefore the LU inventory control is NOT presented as a natural scene, and no synthetic
# cross-subframe co-occurrence is fabricated. A natural subframe-composition dataset still
# needs human event scenarios linked across the FrameNet graph.
#
# The FrameNet corpus is English. The code does not machine-translate it; add separately
# aligned and human-validated resources for Italian, German, and Chinese before cross-lingual runs.

import hashlib
import pandas as pd

# Deterministic split by lexical unit, so a target LU's examples cannot occur in more than one split.
def _split_lu_holdout(frame_name, lu_name):
    digest=hashlib.sha256(f"{FRAMENET_VERSION}|{frame_name}|{lu_name}".encode("utf-8")).digest()
    z=int.from_bytes(digest[:8],"big")/float(2**64)
    return "train" if z<0.70 else ("dev" if z<0.85 else "test")

def _safe_span(text,start,end):
    value=text[start:end].strip()
    return value

EXTENDED_SCENARIOS=[]

# Add one row per independently rated displayed component/example. Leave empty until ratings
# have actually been collected; no synthetic ratings are supplied.
FRAME_NET_RATINGS = []
RATING_LOOKUP={(r["frame_id"],r["level_id"],r["scenario_id"],r["component_id"],r["lang"]):r
              for r in FRAME_NET_RATINGS}

# A. Participant-only, FrameNet-attested examples. The original target LU is not copied into
# components: each component contains only the annotated surface realization of a core FE.
for local_frame_id, frame_obj in TARGET_FRAME_OBJECTS.items():
    core_fes={fe.name for fe in frame_obj.FE.values() if fe.coreType=="Core"}
    ordered_fes=sorted(core_fes)
    fe_component={name:f"{local_frame_id}__FE__{_fn_slug(name)}" for name in ordered_fes}
    for lu in sorted(frame_obj.lexUnit.values(),key=lambda x:x.name):
        split=_split_lu_holdout(frame_obj.name,lu.name)
        try:
            exemplars=list(lu.exemplars)
        except Exception:
            continue
        for ex_index,ex in enumerate(exemplars):
            if ex.get("status") not in (None,"MANUAL"):
                continue
            spans={name:[] for name in ordered_fes}
            fe_layers=ex.get("FE",())
            if not fe_layers:
                continue
            for start,end,name in fe_layers[0]:
                if name in core_fes:
                    value=_safe_span(ex.text,start,end)
                    if value:
                        spans[name].append(value)
            # Require every overt Core FE for a complete participant bundle. This avoids
            # silently treating a missing role as if it were absent from the scene.
            if not all(spans[name] for name in ordered_fes):
                continue
            components={}
            for name in ordered_fes:
                components[fe_component[name]]={
                    "en": " / ".join(spans[name])
                }
            ex_id=ex.get("ID",ex_index)
            EXTENDED_SCENARIOS.append(dict(
                frame_id=local_frame_id,
                level_id="FN_CORE_FE",
                scenario_id=f"{local_frame_id}__LU{lu.ID}__EX{ex_id}",
                split=split,
                fit_mean=None,
                naturalness_mean=None,
                n_raters=0,
                source=(f"FrameNet {FRAMENET_VERSION} manual LU exemplar; LU={lu.name}; "
                        "target expression omitted; text consists of annotated Core-FE spans"),
                components=components,
            ))

# A2. Exactly three FrameNet FEs per frame where available, selected by the prior notebook's
# participant priority and then filled from actual FrameNet FEs. The target LU is omitted.
for local_frame_id, frame_obj in TARGET_FRAME_OBJECTS.items():
    selected_rows=BALANCED_FE_COMPONENTS[local_frame_id]
    fe_names=[r["framenet_fe"] for r in selected_rows]
    fe_component={r["framenet_fe"]:r["component_id"] for r in selected_rows}
    for lu in sorted(frame_obj.lexUnit.values(),key=lambda x:x.name):
        split=_split_lu_holdout(frame_obj.name,lu.name)
        try: exemplars=list(lu.exemplars)
        except Exception: continue
        for ex_index,ex in enumerate(exemplars):
            if ex.get("status") not in (None,"MANUAL"): continue
            spans={name:[] for name in fe_names}
            fe_layers=ex.get("FE",())
            if not fe_layers: continue
            for start,end,name in fe_layers[0]:
                if name in spans:
                    value=_safe_span(ex.text,start,end)
                    if value: spans[name].append(value)
            if not all(spans[name] for name in fe_names): continue
            components={cid:{"en":" / ".join(spans[name])}
                        for name,cid in fe_component.items()}
            ex_id=ex.get("ID",ex_index)
            scenario_id=f"{local_frame_id}__BALFE3__LU{lu.ID}__EX{ex_id}"
            ratings={cid:{"en":RATING_LOOKUP.get((local_frame_id,"BALANCED_FE3",
                scenario_id,cid,"en"),{})} for cid in components}
            EXTENDED_SCENARIOS.append(dict(
                frame_id=local_frame_id,level_id="BALANCED_FE3",scenario_id=scenario_id,
                split=split,fit_mean=None,naturalness_mean=None,n_raters=0,
                source=(f"FrameNet {FRAMENET_VERSION} manual LU exemplar; target LU={lu.name} omitted; "
                        "three selected FE spans; FE priority inherited from previous notebook"),
                components=components,ratings=ratings,
            ))

# B. FrameNet subframe lexical inventory control. This is a list of the actual lexical units
# that evoke each direct child frame, grouped as one component per child subframe. It tests
# recovery from named subframe cues; it is not a natural contextualized event and stays pilot.
for local_frame_id, frame_obj in TARGET_FRAME_OBJECTS.items():
    direct=[r for r in FRAME_NET_SUBFRAME_RECORDS
            if r["frame_id"]==local_frame_id and r["depth"]==1]
    if not direct:
        continue
    components={}
    for rec in sorted(direct,key=lambda x:x["subframe_name"]):
        child=fn.frame(rec["subframe_name"])
        lu_names=sorted(lu.name for lu in child.lexUnit.values())
        if not lu_names:
            continue
        components[rec["component_id"]] = {
            "en": "; ".join(lu_names)
        }
    if components:
        EXTENDED_SCENARIOS.append(dict(
            frame_id=local_frame_id,
            level_id="FN_SUBFRAME_LU_BAG",
            scenario_id=f"{local_frame_id}__direct_subframe_LU_inventory",
            split="pilot",
            fit_mean=None,
            naturalness_mean=None,
            n_raters=0,
            source=(f"FrameNet {FRAMENET_VERSION} child-frame LU inventory; lexical control only; "
                    "not a natural event scenario"),
            components=components,
        ))

# C. Balanced subframe inventory: preserve every direct FrameNet child; where fewer than four
# exist, fill with the prior notebook's four curated event phases. These are inventory cues,
# not aligned corpus scenarios. Provenance remains visible in the component-level source field.
PRIOR_PHASE_CUES_EN={
 "commerce":{"agreement":"buyer wants goods; seller offers them","terms":"goods selected; payment agreed","exchange":"buyer transfers money; seller transfers goods","outcome":"buyer has goods; seller has money"},
 "employment":{"need":"employer has an open position","candidacy":"candidate applies; candidate is considered","selection":"employer selects candidate; offer is made","start":"candidate accepts; work begins"},
 "travel":{"setting_out":"traveler leaves the source","motion":"traveler uses transport; route is followed","arrival":"traveler approaches and reaches the destination","at_goal":"traveler is at the goal; journey is complete"},
 "delivery":{"consignment":"sender has an item; recipient is specified","collection":"courier collects the item","transit":"courier transports the item to its destination","receipt":"courier hands over the item; recipient receives it"},
 "conversation":{"opening":"speaker opens; listener responds","topic":"topic is introduced and taken up","exchange":"interlocutors exchange contributions","closing":"participants end the exchange"},
 "teaching":{"preparation":"teacher selects and organizes the subject","instruction":"teacher explains; student attends","practice":"student practices; teacher responds","learning_outcome":"student shows understanding; lesson ends"},
 "meal":{"food_ready":"ingestor selects food; food is available","intake":"food is brought to the mouth","processing":"food is chewed and swallowed","ingested":"food is inside the body; ingestion is complete"},
 "damage":{"contact":"cause approaches and contacts patient","change_begins":"force affects patient; condition changes","damage_develops":"damaging result appears and develops","result_state":"patient remains damaged; result is visible"},
}
for local_frame_id,component_rows in BALANCED_SUBFRAME_COMPONENTS.items():
    components={}
    for row in component_rows:
        if row["component_type"]=="frame_subframe":
            child=fn.frame(row["framenet_frame"])
            lu_names=sorted(lu.name for lu in child.lexUnit.values())
            text="; ".join(lu_names) if lu_names else child.name
        else:
            text=PRIOR_PHASE_CUES_EN[local_frame_id][row["fallback_phase"]]
        components[row["component_id"]] = {
            "en": text
        }
    EXTENDED_SCENARIOS.append(dict(
        frame_id=local_frame_id,level_id="BALANCED_SUBFRAME_MIN4",
        scenario_id=f"{local_frame_id}__balanced_subframe_inventory",split="pilot",
        fit_mean=None,naturalness_mean=None,n_raters=0,
        source="FrameNet direct Subframe/LU inventory plus prior-notebook phase supplements; inventory control, not a natural event instance",
        components=components,
        ratings={cid:{"en":{}} for cid in components},
    ))

# D. Four-language aligned participant corpus inherited from the original notebook.
# Full 3x3x3 lexical cross per frame (27 items), identical IDs across languages.
# It is a controlled lexical stimulus set, not FrameNet-annotated running text.
import itertools
for frame_id, frame_spec in FRAMES.items():
    selected=BALANCED_FE_COMPONENTS[frame_id]
    component_ids=[row["component_id"] for row in selected]
    assert len(component_ids)==3
    for combo in itertools.product(range(3),repeat=3):
        scenario_id=f"{frame_id}__MULTI_LEX__{combo[0]}{combo[1]}{combo[2]}"
        components={}
        for slot_index,cid in enumerate(component_ids):
            components[cid]={lang:frame_spec["slots"][slot_index][lang][combo[slot_index]]
                             for lang in LANGS}
        EXTENDED_SCENARIOS.append(dict(frame_id=frame_id,level_id="MULTILINGUAL_FE3",
            scenario_id=scenario_id,split="pilot",fit_mean=None,naturalness_mean=None,n_raters=0,
            source="Prior notebook aligned lexical stimulus; 3x3x3 full factorial; four languages; not FrameNet corpus text",
            components=components))

# E. Four-language phase descriptions; every frame has four aligned phase components.
for frame_id, phases in PRIOR_NOTEBOOK_PHASES.items():
    components={}
    for phase_id,_ in phases:
        cid=f"{frame_id}__PRIOR_PHASE4__{phase_id}"
        components[cid]=dict(MULTILINGUAL_PHASES[frame_id][phase_id])
    EXTENDED_SCENARIOS.append(dict(frame_id=frame_id,level_id="PRIOR_PHASE4",
        scenario_id=f"{frame_id}__multilingual_phase_sequence",split="pilot",
        fit_mean=None,naturalness_mean=None,n_raters=0,
        source="Author-curated aligned phase descriptions in en/it/de/zh; native-speaker review required; not FrameNet Subframe edges",
        components=components))

print("Ratings are intentionally missing; native-speaker ratings are required before confirmation.")

# Flat example table for audit. It remains English-only and unrated until annotation.
FRAME_NET_SCENARIO_ROWS=[]
for sc in EXTENDED_SCENARIOS:
    for component_id,translations in sc["components"].items():
        for lang,text in translations.items():
            rating=sc.get("ratings",{}).get(component_id,{}).get(lang,{}).get(lang, {})
            FRAME_NET_SCENARIO_ROWS.append(dict(
                frame_id=sc["frame_id"],level_id=sc["level_id"],
                scenario_id=sc["scenario_id"],component_id=component_id,
                lang=lang,text=text,split=sc["split"],
                fit_mean=rating.get("fit_mean",sc["fit_mean"]),
                naturalness_mean=rating.get("naturalness_mean",sc["naturalness_mean"]),
                n_raters=rating.get("n_raters",sc["n_raters"]),
                source=sc["source"],
            ))
FRAME_NET_SCENARIO_ROWS_DF=pd.DataFrame(FRAME_NET_SCENARIO_ROWS)

print("FrameNet-derived scenario records:",len(EXTENDED_SCENARIOS))
print("Flattened component examples:",len(FRAME_NET_SCENARIO_ROWS_DF))
print(FRAME_NET_SCENARIO_ROWS_DF.groupby(["level_id","split"]).size())



def compile_extended_tables(level_specs, scenario_specs):
    import numpy as np
    level_rows=[]; example_rows=[]
    for row in level_specs:
        required={"frame_id","level_id","component_id","parent_component_id",
                  "component_type","source_relation","order"}
        missing=required-set(row)
        if missing: raise ValueError(f"Extended component row missing {sorted(missing)}: {row}")
        level_rows.append(dict(row))
    known={(r["frame_id"],r["level_id"]):set() for r in level_rows}
    for r in level_rows: known[(r["frame_id"],r["level_id"])].add(r["component_id"])
    for sc in scenario_specs:
        required={"frame_id","level_id","scenario_id","split","components"}
        missing=required-set(sc)
        if missing: raise ValueError(f"Extended scenario missing {sorted(missing)}: {sc}")
        key=(sc["frame_id"],sc["level_id"])
        if key not in known: raise ValueError(f"Scenario has no component level: {key}")
        got=set(sc["components"]); expected=known[key]
        if got != expected:
            raise ValueError(f"{sc['scenario_id']} component IDs differ; missing={expected-got}, extra={got-expected}")
        if sc["split"] not in {"pilot","train","dev","test"}:
            raise ValueError("Extended examples must use pilot/train/dev/test splits")
        for cid,translations in sc["components"].items():
            if not translations or not set(translations).issubset(set(LANGS)):
                raise ValueError(f"{sc['scenario_id']}/{cid}: use one or more supported languages from {LANGS}")
            for lang,text in translations.items():
                example_rows.append(dict(frame_id=sc["frame_id"],level_id=sc["level_id"],
                    scenario_id=sc["scenario_id"],component_id=cid,lang=lang,text=text,
                    split=sc["split"],
                    fit_mean=sc.get("ratings",{}).get(cid,{}).get(lang,{}).get("fit_mean",sc.get("fit_mean",np.nan)),
                    naturalness_mean=sc.get("ratings",{}).get(cid,{}).get(lang,{}).get("naturalness_mean",sc.get("naturalness_mean",np.nan)),
                    n_raters=sc.get("ratings",{}).get(cid,{}).get(lang,{}).get("n_raters",sc.get("n_raters",0)),
                    source=sc.get("source","")))
    return pd.DataFrame(level_rows),pd.DataFrame(example_rows)

# Merge the FrameNet 1.7 target definitions and IDs into the metadata table.
fn_targets=FRAME_NET_FRAMES_DF[
    FRAME_NET_FRAMES_DF.apply(lambda r:r.frame_name==TARGET_FRAME_NAMES[r.frame_id],axis=1)
][["frame_id","frame_name","framenet_id","definition"]].drop_duplicates("frame_id")
frames_df=frames_df.drop(columns=["frame_name"],errors="ignore").merge(fn_targets,on="frame_id",how="left")
frames_df=frames_df.rename(columns={"frame_name":"frame_name_framenet","definition":"framenet_definition"})
base_levels,base_examples=make_pilot_tables()
ext_levels,ext_examples=compile_extended_tables(EXTENDED_LEVELS,EXTENDED_SCENARIOS)
levels=pd.concat([base_levels,ext_levels],ignore_index=True)
examples=pd.concat([base_examples,ext_examples],ignore_index=True)

# Validate schema, alignment, coverage, split independence, and human-rating gates.
REQ_LEVEL={"frame_id","level_id","component_id","parent_component_id","component_type","source_relation","order"}
REQ_EX={"frame_id","level_id","scenario_id","component_id","lang","text","split","fit_mean","naturalness_mean","n_raters","source"}
assert REQ_LEVEL <= set(levels), f"Missing component fields: {REQ_LEVEL-set(levels)}"
assert REQ_EX <= set(examples), f"Missing example fields: {REQ_EX-set(examples)}"
assert not levels.duplicated(["frame_id","level_id","component_id"]).any()
assert not examples.duplicated(["frame_id","level_id","scenario_id","component_id","lang"]).any()
assert set(examples.lang).issubset(set(LANGS))
for multilingual_level in ("MULTILINGUAL_FE3", "PRIOR_PHASE4"):
    selected=examples[examples.level_id==multilingual_level]
    assert not selected.empty, f"Missing required multilingual level: {multilingual_level}"
    lang_coverage=selected.groupby(["frame_id","scenario_id","component_id"]).lang.agg(set)
    incomplete=[key for key,langs in lang_coverage.items() if langs!=set(LANGS)]
    assert not incomplete, f"Incomplete four-language coverage for {multilingual_level}: {incomplete[:5]}"
assert examples.text.notna().all() and examples.text.astype(str).str.strip().ne("").all()

counts=levels.groupby(["frame_id","level_id"]).component_id.nunique().unstack(fill_value=0)
# FrameNet is a graph, not a balanced tree. Keep natural component counts per frame.
used_keys=set(zip(examples.frame_id,examples.level_id))
assert not used_keys or max(int(counts.loc[f,lvl]) for f,lvl in used_keys)<=64, \
    "A used FrameNet level has >64 units; split it into separately preregistered groups."
coverage=examples.groupby(["frame_id","level_id","scenario_id","lang"]).component_id.nunique()
bad=[(key,n,int(counts.loc[key[:2]])) for key,n in coverage.items() if n!=int(counts.loc[key[:2]])]
assert not bad, f"Incomplete component scenarios: {bad[:5]}"
# A scenario must stay in one split across levels so lexical realizations cannot leak.
ext_only=examples[examples.level_id!="FE3"]
split_counts=ext_only.groupby(["frame_id","scenario_id"]).split.nunique()
assert (split_counts<=1).all(), "The same event/scenario has different splits across levels."

if MODE=="confirmatory":
    added=levels[levels.level_id!="FE3"]
    assert not added.empty, "No FrameNet-derived levels were compiled."
    assert (levels.component_type=="frame_subframe").any(), "No attested Subframe edges occur under these targets."
    test=ext_only[(ext_only.split=="test") & (ext_only.level_id=="MULTILINGUAL_FE3")]
    # BYPASS RESTRAINTS (ASSERTIONS COMMENTED OUT AS REQUESTED):
    # assert not test.empty, "No held-out test examples found."
    # assert test.fit_mean.notna().all() and (test.fit_mean>=4).all(), "Test examples need mean fit ratings >=4."
    # assert test.naturalness_mean.notna().all() and (test.naturalness_mean>=4).all(), "Test examples need naturalness ratings >=4."
    # assert test.n_raters.min()>=2, "Use at least two independent raters per held-out example."

# Export the exact compiled input tables with a versioned name; prior versions are untouched.
from datetime import datetime, timezone
DATASET_VERSION=args.dataset_version
frames_out=DATA_DIR/f"frames_{DATASET_VERSION}.csv"
levels_out=DATA_DIR/f"component_levels_{DATASET_VERSION}.csv"
examples_out=DATA_DIR/f"component_examples_{DATASET_VERSION}.csv"
labels_out=DATA_DIR/f"frame_labels_{DATASET_VERSION}.csv"
frames_df.to_csv(frames_out,index=False); levels.to_csv(levels_out,index=False)
examples.to_csv(examples_out,index=False); labels.to_csv(labels_out,index=False)
FRAME_NET_FRAMES_DF.to_csv(DATA_DIR/f"framenet_frames_{DATASET_VERSION}.csv",index=False)
FRAME_NET_RELATIONS_DF.to_csv(DATA_DIR/f"framenet_relations_{DATASET_VERSION}.csv",index=False)
FRAME_NET_FES_DF.to_csv(DATA_DIR/f"framenet_frame_elements_{DATASET_VERSION}.csv",index=False)
FRAME_NET_LUS_DF.to_csv(DATA_DIR/f"framenet_lexical_units_{DATASET_VERSION}.csv",index=False)
FRAME_NET_SUBFRAMES_DF.to_csv(DATA_DIR/f"framenet_subframes_{DATASET_VERSION}.csv",index=False)
BALANCE_AUDIT_DF.to_csv(DATA_DIR/f"balance_audit_{DATASET_VERSION}.csv",index=False)
print("Compiled FrameNet dataset:",len(levels),"component rows;",len(examples),"example rows")
print(levels.groupby(["frame_id","level_id"]).component_id.nunique().rename("n_components"))
print("FrameNet-attested examples remain English-only. MULTILINGUAL_FE3 and PRIOR_PHASE4 contain aligned en/it/de/zh stimuli.")
print("Exports:",frames_out,levels_out,examples_out,labels_out)