"""Browser text preparation matching the immutable v2 CPU API."""
import json
import re
from tiny_broca_text_v2 import phonemize
from pronunciation_profile import prepare

BOUNDARY=re.compile(r'(?<=[.!?…])\s+(?=[\"\'(\[]?[A-ZÁÂÃÀÉÊÍÓÔÕÚÇ0-9])')


def prepare_json(text):
    prepared,_=prepare(text)
    prepared=re.sub(r'\s+',' ',prepared).strip()
    if not prepared:
        raise ValueError('Digite um texto para gerar o áudio.')
    if not re.search(r'[.!?…,;:][\"\'”’)\]»]*$',prepared):
        prepared+='.'
    pending=[s for s in BOUNDARY.split(prepared) if re.search(r'\w',s)]
    rows=[]
    while pending:
        sentence=pending.pop(0)
        phones=phonemize(sentence)
        if len(phones.ids)>500:
            parts=re.split(r'(?<=[,;:])\s+',sentence)
            if len(parts)==1:
                words=sentence.split()
                if len(words)<2:raise ValueError('Divida este trecho em frases menores.')
                half=len(words)//2;parts=[' '.join(words[:half]),' '.join(words[half:])]
            pending=parts+pending
        else:
            rows.append({'ids':phones.ids,'stress':phones.stress,'text':' '.join(phones.symbols),'written':sentence})
    if not rows:raise ValueError('Não encontrei palavras nesse texto.')
    return json.dumps(rows,ensure_ascii=False)
