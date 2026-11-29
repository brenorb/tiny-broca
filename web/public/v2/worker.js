// tiny-broca v2: all inference stays in this browser worker. No inference server.
const PYODIDE='https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
importScripts(PYODIDE+'pyodide.js',ORT+'ort.wasm.min.js');
let ROOT='/',config,version,pyodide,prepare,session,noise;
const asset=name=>new URL('assets/'+name,ROOT).href;
const status=(text,progress)=>postMessage({type:'status',text,progress});

async function bytes(name,label){
  const key=asset(name)+'?v='+version;
  let cache=null,data;
  try{cache=await caches.open('tiny-broca-v2-web-'+version);const cached=await cache.match(key);if(cached)data=new Uint8Array(await cached.arrayBuffer());}catch{}
  if(!data){
    const response=await fetch(key);if(!response.ok)throw new Error(label+': HTTP '+response.status);
    const size=Number(response.headers.get('content-length'))||0;
    if(response.body&&size){
      const reader=response.body.getReader(),parts=[];let received=0;
      for(;;){const part=await reader.read();if(part.done)break;parts.push(part.value);received+=part.value.length;status(label,received/size);}
      data=new Uint8Array(received);let offset=0;for(const part of parts){data.set(part,offset);offset+=part.length;}
    }else data=new Uint8Array(await response.arrayBuffer());
  }
  if(config.files[name]){
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),b=>b.toString(16).padStart(2,'0')).join('');
    if(digest!==config.files[name]){if(cache)await cache.delete(key);throw new Error('Arquivo incompleto. Recarregue a página: '+name);}
  }
  if(cache)cache.put(key,new Response(data)).catch(()=>{});
  return data;
}

async function load(base){
  ROOT=base;
  const response=await fetch(asset('config.json'),{cache:'no-store'});
  if(!response.ok)throw new Error('Não foi possível carregar a configuração.');
  config=await response.json();
  version=config.browser_version;
  if(config.oscillator_phase_precision!=='float64')throw new Error('Runtime incompatível com a v2.');
  const frontend=async()=>{
    status('Preparando o texto em português…');pyodide=await loadPyodide({indexURL:PYODIDE});
    for(const [remote,local]of [['text.py','tiny_broca_text_v2.py'],['pronunciation_profile.py','pronunciation_profile.py'],['frontend_bridge.py','frontend_bridge.py']]){
      pyodide.FS.writeFile(local,await bytes(remote,'Carregando o front-end…'));
    }
    pyodide.runPython('from frontend_bridge import prepare_json');prepare=pyodide.globals.get('prepare_json');
  };
  const model=async()=>{
    const data=await bytes('model.onnx','Baixando o modelo v2…');status('Preparando o gerador de voz…');
    ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;
    session=await ort.InferenceSession.create(data,{executionProviders:['wasm']});
    const dataNoise=await bytes('noise-seed42.f32','Preparando a síntese…');
    noise=new Float32Array(dataNoise.buffer,dataNoise.byteOffset,dataNoise.byteLength/4);
  };
  await Promise.all([frontend(),model()]);postMessage({type:'ready',voices:config.voices});
}

async function speak(data){
  const started=performance.now();let mark=started;
  const pieces=JSON.parse(prepare(data.text));const phonemeTime=performance.now()-mark;
  const chunks=[];let modelTime=0;
  for(let index=0;index<pieces.length;index++){
    const phones=pieces[index],count=phones.ids.length;
    const ints=(values,shape)=>new ort.Tensor('int64',BigInt64Array.from(values.map(BigInt)),shape);
    const scalar=value=>new ort.Tensor('float32',Float32Array.from([value]),[1]);
    mark=performance.now();
    const result=await session.run({tokens:ints(phones.ids,[1,count]),stress:ints(phones.stress,[1,count]),
      voice:ints([data.voice],[1]),speed:scalar(data.speed),pitch_shift:scalar(0),pitch_range:scalar(1),
      noise:new ort.Tensor('float32',noise,[1,noise.length])});
    modelTime+=performance.now()-mark;
    const wave=result.audio.data;
    if(wave.length>noise.length)throw new Error('Este trecho ficou muito longo. Divida-o em frases menores.');
    for(const value of wave)if(!Number.isFinite(value))throw new Error('Não foi possível sintetizar esse trecho.');
    chunks.push(wave);
    postMessage({type:'sentence',id:data.id,index,total:pieces.length,phonemes:phones.text});
  }
  const audio=new Float32Array(chunks.reduce((n,c)=>n+c.length,0));let offset=0;
  for(const chunk of chunks){audio.set(chunk,offset);offset+=chunk.length;}
  let peak=0;for(const value of audio)peak=Math.max(peak,Math.abs(value));
  if(peak>.99)for(let i=0;i<audio.length;i++)audio[i]*=.99/peak;
  postMessage({type:'done',id:data.id,audio,sampleRate:config.sample_rate,phonemeTime,modelTime,totalTime:performance.now()-started},[audio.buffer]);
}

onmessage=async({data})=>{
  try{if(data.type==='load')await load(data.base);else if(data.type==='speak')await speak(data);}
  catch(error){postMessage({type:'error',id:data.id,message:String(error?.message||error)});}
};
