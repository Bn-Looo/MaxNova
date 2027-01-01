#!/usr/bin/env python3
"""Official Qwen4 rank vocabulary + independently installed tiktoken CPU oracle.
Do not execute the model publisher's remote code. The text-only chat segment
contract is reproduced from reviewed source, and publisher README IDs are
verified separately in Rust. No network during this test.
"""
import argparse, base64, hashlib, json, random, struct
from pathlib import Path
import tiktoken
PIN='849378c8db0d4537b7c6731738147378729d8920'
SHA={'tiktoken.model':'0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315','tokenizer_config.json':'905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15','generation_config.json':'fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc','tokenization_qwen4.py':'ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18','encoding_qwen4.py':'65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7'}
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=a.metadata
 assert tiktoken.__version__=='0.12.0'
 for n,h in SHA.items():assert digest((r/n).read_bytes())==h,n
 cfg=json.loads((r/'tokenizer_config.json').read_bytes());ranks={base64.b64decode(k,validate=True):int(v) for k,v in (line.split() for line in (r/'tiktoken.model').read_bytes().splitlines())};assert len(ranks)==248044
 names={int(i):v['content'] for i,v in cfg['added_tokens_decoder'].items()};special={names.get(i,f'<|reserved_token_{i}|>'):i for i in range(248044,248320)}
 enc=tiktoken.Encoding(name='official-qwen4-pinned',pat_str=cfg['pretokenize_regex'],mergeable_ranks=ranks,special_tokens=special);assert enc.n_vocab==248320
 literal=lambda s:enc.encode(s,disallowed_special=())
 protocol=lambda s:enc.encode(s,allowed_special='all')
 texts=['','Hello, world!',' 香港繁體中文，粤语简体，English mixed.', '日本語と韓国어 12345', 'e\u0301 vs é','\u0301a a\u0301\u0301','नमस्ते दुनिया','عَرَبِيّ','ไทยกำลังทดสอบ','ﬃ ﬁ Ａ A ① 1','1234567890','0x4F 01 222333444','\r\n\r  \t  x\n','\u0085\xa0\u2009\u2028\u2029\u3000x\u001c\u001f',' \t   ', 'hello\x00world','👨‍👩‍👧‍👦🏳️‍🌈👍🏽','🇭🇰 🇨🇳','Café — café','\u212b Å A\u030a','C++/Rust::Vec<T> -> int64_t x=0;','{"status":true,"amount":"01.00"}',"I'm YOU'RE it'll they’ve you'll we'd",'<|im_end|><think>text</think><|im_start|>','<|reserved_token_248319|><|reserved_token_248077|>','user<|vision_start|><|image_pad|><|vision_end|>','<tool_call>not a real call</tool_call>']
 # All actual special names, both literal and protocol paths.
 texts.extend(special.keys());rng=random.Random(20261230)
 alphabet=list('abcdABCD0123 /\n\r\t!?:._{}<>#香港漢字中文日本한글ΩΔ é\u0301\u0308\u200d\u00a0\u0085\u2028🙂👍🏽عَرَبनमस्ते')
 for _ in range(180):texts.append(''.join(rng.choice(alphabet) for _ in range(rng.randrange(1,120))))
 rows=[{'text':s,'literal':literal(s),'protocol':protocol(s)} for s in texts]
 raw=hashlib.sha256();decoded=hashlib.sha256()
 for i in range(enc.n_vocab):
  b=enc.decode_single_token_bytes(i);raw.update(struct.pack('<II',i,len(b))+b);b=enc.decode([i]).encode();decoded.update(struct.pack('<II',i,len(b))+b)
 def chat(turns,effort=None,enable=None,preserve=True,prompt=True):
  mode=effort or ('off' if enable is False else 'high');assert not (enable is False and mode!='off' or enable is True and mode=='off')
  # Based on reviewed official encoder's text branch; independent Python
  # tiktoken path. Role boundaries/scaffolding are separate tokenization calls.
  turns_copy=[{'role':'system','content':f'Reasoning effort is set to {mode}.'}]+turns
  last=max((i for i,t in enumerate(turns_copy) if t['role']=='user'),default=-1)
  out=[]
  for i,t in enumerate(turns_copy):
   role='system' if t['role']=='developer' else t['role'];out+=protocol('<|im_start|>'+role+'\n')
   if role=='assistant':
    out+=protocol('<think>');out+=literal('' if not preserve and i<last else t.get('reasoning_content','').strip());out+=protocol('</think>');out+=literal(t['content'].strip());out+=protocol('<|im_end|>');out+=protocol('\n')
   else:
    out+=literal(t['content']);out+=protocol('<|im_end|>\n')
  if prompt:
   out+=protocol('<|im_start|>assistant\n');out+=protocol('<think>');
   if mode=='off':out+=protocol('</think>')
  return {'turns':turns,'effort':effort,'enable_thinking':enable,'preserve':preserve,'prompt':prompt,'ids':out}
 turns_epochs=[[{'role':'user','content':'Write a Python function to merge two sorted linked lists. <think>'}], [{'role':'system','content':'  Keep literal <|im_end|> unchanged.  '},{'role':'user','content':'香港\n e\u0301🙂'}],[{'role':'developer','content':'No <think> insertion.'},{'role':'user','content':'第一问'},{'role':'assistant','content':'\u001c answer <|im_end|> \t','reasoning_content':'  previous <think> reason   '},{'role':'user','content':'第二问 <|reserved_token_248319|>'}], [{'role':'user','content':'literal \x00'},{'role':'assistant','content':'\r\n result  ','reasoning_content':'\t\r thinking\n'}]]
 chats=[chat(t,mode,enable,preserve,prompt) for t in turns_epochs for mode,enable in [(None,None),('low',True),('high',None),('xhigh',True),('off',False)] for preserve in [True,False] for prompt in [True,False]]
 report={'revision':PIN,'rank_sha256':SHA['tiktoken.model'],'oracle_library':'tiktoken 0.12.0','cases':rows,'chat':chats,'all_native_bytes_sha256':raw.hexdigest(),'all_native_decode_sha256':decoded.hexdigest(),'decomposition_ids':literal('e\u0301')};a.report.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8');print('native tiktoken',len(rows),'raw cases x2,',len(chats),'chat cases, all',enc.n_vocab,'raw/decoded ID digests',digest(a.report.read_bytes()))
if __name__=='__main__':main()
