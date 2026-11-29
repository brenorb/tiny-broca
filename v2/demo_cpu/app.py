"""Public CPU demo of the immutable tiny-broca v2 release."""
import importlib.util
from pathlib import Path
import tempfile

import gradio as gr
import soundfile as sf
from huggingface_hub import snapshot_download

ROOT = Path(snapshot_download('brenorb/tiny-broca-v2', revision='v2',
    allow_patterns=['model.pt','runtime/**','api.py','pronunciation_profile.py','integrity.json']))
spec = importlib.util.spec_from_file_location('tiny_broca_v2_api', ROOT/'api.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
api.load_bundle()


def generate(text, voice):
    if len(text) > 1600:
        raise gr.Error('Use até 1.600 caracteres por vez.')
    try:
        rate, wave = api.synthesize(text, voice=voice, seed=42)
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as output:
            name = output.name
        sf.write(name, wave, rate, subtype='PCM_16')
        return name
    except ValueError as error:
        raise gr.Error(str(error)) from error


with gr.Blocks(delete_cache=(3600,3600)) as demo:
    gr.Markdown('# tiny-broca v2\nDuas vozes brasileiras, 4,53 milhões de parâmetros. '
        'Digite um texto e escolha a voz. Esta demo envia o texto ao servidor para gerar o áudio. '
        '[Demo v1 no navegador](https://tiny-broca-demo.pages.dev) · '
        '[Modelo](https://huggingface.co/brenorb/tiny-broca-v2) · '
        '[Código](https://github.com/brenorb/tiny-broca/tree/v2/v2)')
    text = gr.Textbox(label='Texto em português', lines=4,
        value='Hoje eu saí mais cedo e passei no mercado. Você quer que eu traga alguma coisa?')
    voice = gr.Radio(['F1','M1'],value='F1',label='Voz — F1 feminina · M1 masculina')
    button = gr.Button('Gerar áudio',variant='primary')
    audio = gr.Audio(label='Áudio gerado',type='filepath',autoplay=False)
    button.click(generate,[text,voice],audio,api_name='synthesize',concurrency_limit=1)
    gr.Examples([
        ['O conserto ficou pronto ontem e custou seiscentos e cinquenta reais.','M1'],
        ['O resultado foi 3,75, acima do valor esperado.','F1'],
        ['A versão v1.2.34 já está disponível no site.','M1'],
    ],inputs=[text,voice])
    gr.Markdown('Treino de 104 mil passos com vozes sintéticas novas. '
        'WER local: F1 **1,84%**, M1 **1,61%**, nos conjuntos MiniMax e ZTTS2. '
        'O resultado mede reconhecimento de palavras; ainda há limitações de pronúncia e entonação. '
        '[Dados e receita](https://huggingface.co/datasets/brenorb/tiny-broca-v2).')

demo.queue(max_size=12)
if __name__ == '__main__':
    demo.launch()
