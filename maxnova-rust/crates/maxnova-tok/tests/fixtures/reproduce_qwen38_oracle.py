"""Independent CPU evidence from publisher-pinned HF Tokenizers, not production runtime."""
import pathlib,json,hashlib,struct,random,sys,urllib.request
import tokenizers
from jinja2 import Environment, nodes
from jinja2.ext import Extension
P=pathlib.Path(sys.argv[1])
SHA={'tokenizer.json':'0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3',
'chat_template.jinja':'af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375',
'tokenizer_config.json':'207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e',
'generation_config.json':'e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e'}
for n,h in SHA.items():
 p=P/n
 if not p.is_file():
  with urllib.request.urlopen('https://huggingface.co/Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0/'+n,timeout=25) as r:b=r.read(32*1024*1024+1)
  assert len(b)<=32*1024*1024 and hashlib.sha256(b).hexdigest()==h
  p.write_bytes(b)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h
assert tokenizers.__version__=='0.22.2'
t=tokenizers.Tokenizer.from_file(str(P/'tokenizer.json'))
class GenerationText(Extension):
 # The publisher's {% generation %} block only tags assistant spans for
 # training-mask tracking. A text-render oracle preserves its body.
 tags={'generation'}
 def parse(self,parser):
  lineno=next(parser.stream).lineno
  body=parser.parse_statements(['name:endgeneration'],drop_needle=True)
  return nodes.Scope(body).set_lineno(lineno)
env=Environment(extensions=[GenerationText],autoescape=False)
def refuse(s):raise ValueError(s)
env.globals['raise_exception']=refuse
template=env.from_string((P/'chat_template.jinja').read_text())
curated=[
 '', 'Hello world!', "I'm here. We've seen it, DON'T you? 'S 're", '你好，世界！香港繁體中文及 English.',
 '  Hello   world\n\n你好  ', '1 23 4567 89012345', '2026-12-30/01:02:03', 'def f(x):\n    return x + 1\n',
 'a\r\nb\n\t\r\n  c\t  d ', 'foo\tbar\vqux\fxx', '  \n    \r\n', '  ...\r\n  !?\n', 'x   !', 'x   y', 'x\t\ty',
 'École Cafe\u0301 naïve république', '\u1100\u1161\u11a8 가 각', 'e\u0301\u0327\u0300 a\u030a',
 'हिन्दी भाषा नमस्ते', 'العَرَبِيَّةُ', 'Ελληνικά Русский 日本語', '你好\ufe0f ❤️ 👩\u200d💻🇭🇰',
 'A\u200bB\u00a0C\u2028D\u202fE', "ſ's ’re ’ll 'İ", 'ABC\u0301!\u0316中文\u0300',
 'foo<|endoftext|>bar<|im_start|>user\n你好<|im_end|>', '<think>分析</think><tool_call>yes</tool_call>',
 'literal <|fim_prefix|><|fim_middle|><|fim_suffix|>', '<|vision_start|><|image_pad|><|vision_end|>',
 'a<|audio_start|><|audio_pad|><|audio_end|>b', '\x00\x01\x1c\x1f\x7f Hello']
rng=random.Random(20261230)
atoms=['我','你','香','港','\n','\r','\t',' ','\u00a0','\u0301','\u0327','e','A','z','1','3','9','!','?',':',"’","'",'é','👩','\u200d','❤','अ','ς','م','𐐀','\u212b','\u1100','\u1161','<think>','<|im_end|>','<tool_call>']
for _ in range(120):curated.append(''.join(rng.choice(atoms) for _ in range(rng.randint(1,50))))
cases=[]
for s in curated:
 ids=t.encode(s,add_special_tokens=False).ids
 cases.append({'text':s,'ids':ids,'decode_all':t.decode(ids,skip_special_tokens=False),'decode_skip':t.decode(ids,skip_special_tokens=True)})
def msg(role,content,reasoning=None):
 j={'role':role,'content':content}
 if reasoning is not None:j['reasoning_content']=reasoning
 return j
templates=[]
for turns in [[msg('user',' 你好，世界！ ')],
 [msg('system','  You are a helpful assistant. '),msg('user','Which tea?')],
 [msg('system',' \t '),msg('user','café')],
 [msg('user','first'),msg('assistant','previous','analysis old'),msg('user','下一題')],
 [msg('system','safe'),msg('user','Hello'),msg('assistant','Done','')]]:
 for mode in ('Disabled','Low','Medium','XHigh'):
  for preserve in (False,True):
   prompt=turns[-1]['role']=='user'
   s=template.render(messages=turns,enable_thinking=mode!='Disabled',reasoning_effort=mode.lower(),tools=None,preserve_thinking=preserve,add_generation_prompt=prompt,add_vision_id=False)
   templates.append({'turns':turns,'mode':mode,'preserve':preserve,'prompt':prompt,'rendered':s,'ids':t.encode(s,add_special_tokens=False).ids})
# Whole assigned vocabulary decoded individually, including partial UTF8.
def digest_decode(skip):
 h=hashlib.sha256()
 for id in range(248077):
  b=t.decode([id],skip_special_tokens=skip).encode()
  h.update(struct.pack('<II',id,len(b)));h.update(b)
 return h.hexdigest()
out={'repository':'Qwen/Qwen3.8-27B','revision':'37561816e66b5b9153b1b64c10968c18c1e6f4a0','hf_tokenizers_version':tokenizers.__version__,
'input_digests':SHA,'decode_full_sha256':digest_decode(False),'decode_skip_sha256':digest_decode(True),'cases':cases,'templates':templates}
pathlib.Path(sys.argv[2]).write_text(json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
print('oracle',len(cases),'encodings/decodings',len(templates),'text templates; full assigned vocabulary',248077,'decoded twice')
print(out['decode_full_sha256'],out['decode_skip_sha256'])
