"""A small LoRA update restricted to five rows of Qwen's language model head."""
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import load_file
MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REV = '7ae557604adf67be50417f59c2c2f167def9a775'
TOOLS = ['answer','notes','quiz','plan','exam']
def load():
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    name=os.getenv('MODEL_PATH',MODEL)
    tok=AutoTokenizer.from_pretrained(name,revision=REV,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(name,revision=REV,torch_dtype=torch.float32).eval()
    model.requires_grad_(False)
    return tok, model

@torch.no_grad()
def features(tok,model,questions):
    prefix='Choose A answer, B notes, C quiz, D timetable, E exam preparation with all tools.\n'
    prompts=[prefix+q+'\nChoice:' for q in questions]
    x=tok(prompts,padding=True,return_tensors='pt',truncation=True,max_length=256)
    h=model.model(**x,use_cache=False).last_hidden_state[:,-1].float()
    ids=[tok.encode(k,add_special_tokens=False)[0] for k in 'ABCDE']
    return h, h @ model.lm_head.weight[ids].float().T

def route(tok,model,q):
    h,base=features(tok,model,[q])
    weights=load_file('router.safetensors')
    return TOOLS[(base+h@weights['A']@weights['B']).argmax().item()]
