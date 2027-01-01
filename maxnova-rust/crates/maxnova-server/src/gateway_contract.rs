//! Shared OpenAI/Anthropic/Responses output and tool-history contracts.
//! A tool request never runs the tool on the host. Strict forced tools use
//! the native token-masked JSON argument generator; ordinary prompt tools
//! are explicitly not native schema-constrained generation.
use crate::backend::BackendError;
use maxnova_core::NativeJsonConstraint;
use serde_json::{json,Value,Map};
use std::collections::{BTreeMap,BTreeSet};
use serde::de::{Deserialize,Deserializer,Visitor,MapAccess,SeqAccess,Error};

const MAX_TOOLS:usize=256;const MAX_HISTORY:usize=4096;const MAX_ARG_BYTES:usize=262144;
pub const MAX_INFERENCE_BODY_BYTES:usize=32*1024*1024;
const MAX_TEXT_BYTES:usize=MAX_INFERENCE_BODY_BYTES;
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D:Deserializer<'de>>(d:D)->Result<Self,D::Error>{
        struct V;
        impl<'de> Visitor<'de> for V {type Value=Unique;
            fn expecting(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{f.write_str("JSON without duplicate keys")}
            fn visit_bool<E:Error>(self,v:bool)->Result<Unique,E>{Ok(Unique(json!(v)))}
            fn visit_i64<E:Error>(self,v:i64)->Result<Unique,E>{Ok(Unique(json!(v)))}
            fn visit_u64<E:Error>(self,v:u64)->Result<Unique,E>{Ok(Unique(json!(v)))}
            fn visit_f64<E:Error>(self,v:f64)->Result<Unique,E>{serde_json::Number::from_f64(v).map(|x|Unique(Value::Number(x))).ok_or_else(||E::custom("nonfinite JSON number"))}
            fn visit_str<E:Error>(self,v:&str)->Result<Unique,E>{Ok(Unique(json!(v)))}
            fn visit_string<E:Error>(self,v:String)->Result<Unique,E>{Ok(Unique(json!(v)))}
            fn visit_unit<E:Error>(self)->Result<Unique,E>{Ok(Unique(Value::Null))}
            fn visit_none<E:Error>(self)->Result<Unique,E>{Ok(Unique(Value::Null))}
            fn visit_seq<A:SeqAccess<'de>>(self,mut a:A)->Result<Unique,A::Error>{let mut out=Vec::new();while let Some(Unique(v))=a.next_element()?{out.push(v);}Ok(Unique(Value::Array(out)))}
            fn visit_map<A:MapAccess<'de>>(self,mut a:A)->Result<Unique,A::Error>{let mut out=Map::new();while let Some(k)=a.next_key::<String>()?{if out.contains_key(&k){return Err(A::Error::custom("duplicate JSON key"));}let Unique(v)=a.next_value()?;out.insert(k,v);}Ok(Unique(Value::Object(out)))}
        }d.deserialize_any(V)
    }
}
pub(crate) fn parse_unique(s:&[u8])->Result<Value,BackendError>{if s.len()>MAX_TEXT_BYTES{return Err(BackendError::new(413,format!("请求体超出大小上限 ({} > {} 字节) / Payload Too Large: JSON request body exceeds {} byte limit",s.len(),MAX_TEXT_BYTES,MAX_TEXT_BYTES)))}let Unique(v)=serde_json::from_slice(s).map_err(|e|BackendError::bad_request(format!("invalid JSON: {e}")))?;Ok(v)}
fn name_valid(s:&str)->bool{!s.is_empty()&&s.len()<=128&&s.bytes().all(|b|b.is_ascii_alphanumeric()||b"-_.:".contains(&b))}
fn call_id_valid(s:&str)->bool{!s.is_empty()&&s.len()<=128&&s.bytes().all(|b|b.is_ascii_alphanumeric()||b"-_:".contains(&b))}
fn args_object(v:&Value)->Result<Value,BackendError>{let s=v.as_str().ok_or_else(||BackendError::bad_request("tool arguments must be a JSON string"))?;if s.len()>MAX_ARG_BYTES{return Err(BackendError::new(413,"tool arguments too large"));}let val=parse_unique(s.as_bytes())?;if !val.is_object(){return Err(BackendError::bad_request("tool arguments must encode an object"))}Ok(val)}

#[derive(Debug,Clone)]pub struct NativeRequest{pub grammar:NativeJsonConstraint,pub forced_tool:Option<String>}
#[derive(Debug,Clone)] struct ToolDef{schema:Value,strict:bool}
#[derive(Debug,Clone,PartialEq,Eq)] enum Choice{None,Auto,Required,Forced(String)}
#[derive(Debug,Clone)]pub(crate) struct ToolContract{defs:BTreeMap<String,ToolDef>,choice:Choice,history_ids:BTreeSet<String>,parallel:bool}
impl ToolContract {
    pub fn parse(tools:Option<&[Value]>,choice:Option<&Value>,messages:&[Value],parallel:bool)->Result<Self,BackendError>{
        let tools=tools.unwrap_or_default();if tools.len()>MAX_TOOLS{return Err(BackendError::new(413,"tool definition limit"));}
        let mut defs=BTreeMap::new();
        for t in tools{let f=if let Some(f)=t.get("function") {if t.get("type").and_then(Value::as_str)!=Some("function"){return Err(BackendError::bad_request("only function tools supported"));}f}else{if t.get("type").is_some_and(|v|v!="function"){return Err(BackendError::bad_request("only function tools supported"));}t};
            let name=f.get("name").and_then(Value::as_str).filter(|n|name_valid(n)).ok_or_else(||BackendError::bad_request("invalid tool name"))?;
            let strict=match f.get("strict").or_else(||t.get("strict")){None=>false,Some(Value::Bool(b))=>*b,_=>return Err(BackendError::bad_request("strict tool flag must be boolean"))};
            let schema=f.get("parameters").cloned().unwrap_or_else(||json!({"type":"object"}));
            if !schema.is_object()||serde_json::to_vec(&schema).map_or(true,|v|v.len()>MAX_ARG_BYTES){return Err(BackendError::bad_request("invalid/large tool schema"));}
            if defs.insert(name.into(),ToolDef{schema,strict}).is_some(){return Err(BackendError::bad_request("duplicate tool name"));}
        }
        let choice=match choice{None|Some(Value::Null)=>if defs.is_empty(){Choice::None}else{Choice::Auto},Some(Value::String(s))=>match s.as_str(){"none"=>Choice::None,"auto"=>Choice::Auto,"required"|"any"=>Choice::Required,_=>return Err(BackendError::bad_request("invalid tool_choice"))},Some(v) if v.is_object()=>{
            let n=v.pointer("/function/name").or_else(||v.get("name")).and_then(Value::as_str).filter(|n|name_valid(n)).ok_or_else(||BackendError::bad_request("forced tool_choice requires name"))?;
            if v.get("type").is_some_and(|t|t!="function"&&t!="tool"){return Err(BackendError::bad_request("invalid forced tool type"));}Choice::Forced(n.into())},_=>return Err(BackendError::bad_request("invalid tool_choice"))};
        if defs.is_empty()&&!matches!(choice,Choice::None){return Err(BackendError::bad_request("tool_choice without tools"));}
        if let Choice::Forced(n)=&choice{if !defs.contains_key(n){return Err(BackendError::bad_request("forced tool not declared"));}}
        let history_ids=validate_history(messages)?;
        Ok(Self{defs,choice,history_ids,parallel})
    }
    pub fn allowed(&self)->bool{!self.defs.is_empty()&&self.choice!=Choice::None}
    pub fn requires_tool(&self)->bool{matches!(self.choice,Choice::Required|Choice::Forced(_))}
    pub fn can_stream_tool(&self,name:&str,already_emitted:usize)->bool{
        self.allowed()
            && self.defs.contains_key(name)
            && already_emitted<MAX_TOOLS
            && (self.parallel || already_emitted==0)
            && !matches!(&self.choice,Choice::Forced(want) if want!=name)
    }
    pub fn next_call_id(&self,used_ids:&BTreeSet<String>)->String{
        loop{
            let x=format!("call_{}",uuid::Uuid::new_v4().simple());
            if !self.history_ids.contains(&x) && !used_ids.contains(&x){return x;}
        }
    }
    pub fn param_schema_types(&self,tool_name:&str,param_name:&str)->Vec<String>{
        let mut types=Vec::new();
        if let Some(def)=self.defs.get(tool_name){
            if let Some(ps)=def.schema.get("properties").and_then(Value::as_object).and_then(|p|p.get(param_name)){
                collect_schema_types(ps,&mut types);
            }
        }
        types
    }
    pub fn param_is_strict_string(&self,tool_name:&str,param_name:&str)->bool{
        let types=self.param_schema_types(tool_name,param_name);
        types.first().map(String::as_str)==Some("string")
    }
    pub fn native_forced(&self)->Result<Option<NativeRequest>,BackendError>{
        if !self.allowed()||!self.defs.values().any(|x|x.strict){return Ok(None);}
        let n=match &self.choice{Choice::Forced(n)=>n,Choice::Required if self.defs.len()==1=>self.defs.keys().next().unwrap(),_=>return Err(BackendError::new(422,"native strict tools require one explicitly forced function; automatic/multi-tool selection not constrained"))};
        if !self.defs[n].strict{return Ok(None);}
        let schema=&self.defs[n].schema;
        let g=NativeJsonConstraint::Schema{schema:serde_json::to_string(schema).map_err(|e|BackendError::bad_request(e.to_string()))?};
        g.validate().map_err(|e|BackendError::new(422,e.to_string()))?;
        Ok(Some(NativeRequest{grammar:g,forced_tool:Some(n.clone())}))
    }
    pub fn sanitize_call(&self,call:&Value,previous:&[Value])->Result<Value,BackendError>{
        if !self.allowed(){return Err(BackendError::new(502,"worker produced an unsolicited tool call"));}
        let n=call.pointer("/function/name").and_then(Value::as_str).filter(|n|self.defs.contains_key(*n)).ok_or_else(||BackendError::new(502,"worker called undeclared tool"))?;
        if matches!(&self.choice,Choice::Forced(want) if want!=n)||previous.len()>=MAX_TOOLS||!self.parallel&&!previous.is_empty(){return Err(BackendError::new(502,"worker violated tool choice/count"));}
        let mut arg=args_object(call.pointer("/function/arguments").unwrap_or(&Value::Null)).map_err(|e|BackendError::new(502,e.message))?;
        let is_xml_raw=call.get("_xml_raw").and_then(Value::as_bool)==Some(true);
        if is_xml_raw{
            let props=self.defs[n].schema.get("properties").and_then(Value::as_object);
            if let Some(obj)=arg.as_object_mut(){
                let mut types=Vec::new();
                for (k,v) in obj.iter_mut(){
                    if let Value::String(raw)=v{
                        types.clear();
                        if let Some(ps)=props.and_then(|p|p.get(k)){
                            collect_schema_types(ps,&mut types);
                        }
                        *v=coerce_xml_value(raw,&types)?;
                    }
                }
            }
        }
        // Never trust model-proposed IDs. Server creates an unambiguous new
        // call ID, independent from prompt, service and any historical ID.
        let id=loop{let x=format!("call_{}",uuid::Uuid::new_v4().simple());if !self.history_ids.contains(&x)&&!previous.iter().any(|v|v["id"]==x){break x;}};
        Ok(json!({"id":id,"type":"function","function":{"name":n,"arguments":serde_json::to_string(&arg).map_err(|e|BackendError::new(502,e.to_string()))?}}))
    }
    pub fn require_output(&self,calls:&[Value])->Result<(),BackendError>{if matches!(self.choice,Choice::Required|Choice::Forced(_))&&calls.is_empty(){return Err(BackendError::new(502,"worker did not produce required tool call"));}if matches!(self.choice,Choice::Forced(_))&&calls.len()!=1{return Err(BackendError::new(502,"forced tool requires exactly one call"));}Ok(())}
    pub fn validate_emitted_call(&self,call:&Value,previous:&[Value])->Result<(),BackendError>{
        if !self.allowed(){return Err(BackendError::new(502,"worker produced an unsolicited tool call"));}
        let n=call.pointer("/function/name").and_then(Value::as_str).filter(|n|self.defs.contains_key(*n)).ok_or_else(||BackendError::new(502,"worker called undeclared tool"))?;
        if matches!(&self.choice,Choice::Forced(want) if want!=n)||previous.len()>=MAX_TOOLS||!self.parallel&&!previous.is_empty(){return Err(BackendError::new(502,"worker violated tool choice/count"));}
        let _=args_object(call.pointer("/function/arguments").unwrap_or(&Value::Null)).map_err(|e|BackendError::new(502,e.message))?;
        Ok(())
    }
}
fn validate_history(messages:&[Value])->Result<BTreeSet<String>,BackendError>{
    if messages.len()>MAX_HISTORY{return Err(BackendError::new(413,"message history limit"));}
    let mut pending=BTreeSet::<String>::new();let mut used=BTreeSet::new();
    for m in messages{let role=m.get("role").and_then(Value::as_str).filter(|r|matches!(*r,"system"|"developer"|"user"|"assistant"|"tool")).ok_or_else(||BackendError::bad_request("invalid message role"))?;
        if role=="tool"{let id=m.get("tool_call_id").and_then(Value::as_str).filter(|id|call_id_valid(id)).ok_or_else(||BackendError::bad_request("invalid tool result call ID"))?;
            if !pending.remove(id){return Err(BackendError::bad_request("unmatched, repeated or out-of-order tool result"));}if !m.get("content").is_some_and(Value::is_string){return Err(BackendError::bad_request("tool result must be a text string"));}continue;
        }
        if !pending.is_empty(){return Err(BackendError::bad_request("outstanding tool calls must receive results before next turn"));}
        if let Some(t)=m.get("tool_calls").filter(|v|!v.is_null()){
            if role!="assistant"{return Err(BackendError::bad_request("tool calls must belong to assistant history"));}
            let arr=t.as_array().filter(|a|a.len()<=MAX_TOOLS).ok_or_else(||BackendError::bad_request("invalid historical tool_calls"))?;
            for tc in arr{let id=tc.get("id").and_then(Value::as_str).filter(|id|call_id_valid(id)).ok_or_else(||BackendError::bad_request("invalid historical call ID"))?;
                let n=tc.pointer("/function/name").and_then(Value::as_str).filter(|n|name_valid(n)).ok_or_else(||BackendError::bad_request("invalid historical function name"))?;let _=n;
                args_object(tc.pointer("/function/arguments").unwrap_or(&Value::Null))?;
                if tc.get("type").is_some_and(|v|v!="function")||!used.insert(id.to_owned()){return Err(BackendError::bad_request("duplicate or invalid historical tool call"));}pending.insert(id.to_owned());}
        }
    }
    if !pending.is_empty(){return Err(BackendError::bad_request("missing result for previous tool call"));}Ok(used)
}
pub(crate) fn output_plan(format:Option<&Value>,tools:&ToolContract,stream:bool)->Result<Option<NativeRequest>,BackendError>{
    let forced=tools.native_forced()?;
    let format=match format{None=>None,Some(f)=>match f.get("type").and_then(Value::as_str){Some("text")=>None,Some("json_object")=>Some(NativeJsonConstraint::Object),Some("json_schema")=>{
        let schema=f.pointer("/json_schema/schema").or_else(||f.get("schema")).ok_or_else(||BackendError::bad_request("JSON Schema missing schema"))?;
        let g=NativeJsonConstraint::Schema{schema:serde_json::to_string(schema).map_err(|e|BackendError::bad_request(e.to_string()))?};g.validate().map_err(|e|BackendError::new(422,e.to_string()))?;Some(g)
    },_=>return Err(BackendError::bad_request("unsupported response_format"))}};
    if format.is_some()&&tools.allowed(){return Err(BackendError::new(422,"cannot combine JSON response_format with tool calls"));}
    let n=forced.or_else(||format.map(|grammar|NativeRequest{grammar,forced_tool:None}));
    if stream&&n.as_ref().is_some_and(|n|n.forced_tool.is_some()){return Err(BackendError::new(422,"native strict tool call arguments require complete nonstreaming validation"));}Ok(n)
}

// Schema-aware XML parameter coercion adapted from Qwenox `src/api/toolparse.cpp`
// (AGPL-3.0, commit 8c07c72) and `gufo b722a61` for Python literal rewriting.
fn python_literals_to_json(value:&str)->String{
    let mut out=String::with_capacity(value.len());
    let bytes=value.as_bytes();
    let mut in_string=false;
    let mut i=0;
    while i<bytes.len(){
        let b=bytes[i];
        if in_string{
            if b==b'\\' && i+1<bytes.len(){
                let ch_start=i+1;
                let next_end=value[ch_start..].chars().next().map(|c|ch_start+c.len_utf8()).unwrap_or(bytes.len());
                out.push_str(&value[i..next_end]);
                i=next_end;
            }else{
                let next_end=value[i..].chars().next().map(|c|i+c.len_utf8()).unwrap_or(bytes.len());
                out.push_str(&value[i..next_end]);
                if b==b'"'{in_string=false;}
                i=next_end;
            }
            continue;
        }
        if !b.is_ascii_alphabetic(){
            let next_end=value[i..].chars().next().map(|c|i+c.len_utf8()).unwrap_or(bytes.len());
            out.push_str(&value[i..next_end]);
            if b==b'"'{in_string=true;}
            i=next_end;
            continue;
        }
        let mut end=i;
        while end<bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end]==b'_'){
            end+=1;
        }
        let word=&value[i..end];
        out.push_str(match word{
            "True"=>"true",
            "False"=>"false",
            "None"=>"null",
            _=>word,
        });
        i=end;
    }
    out
}

fn collect_schema_types(schema:&Value,result:&mut Vec<String>){
    let Some(obj)=schema.as_object() else{return;};
    if let Some(t)=obj.get("type"){
        if let Some(s)=t.as_str(){
            result.push(s.to_owned());
        }else if let Some(arr)=t.as_array(){
            for item in arr{
                if let Some(s)=item.as_str(){result.push(s.to_owned());}
            }
        }
    }
    if let Some(any_of)=obj.get("anyOf").and_then(Value::as_array){
        for item in any_of{collect_schema_types(item,result);}
    }
    if obj.get("nullable").and_then(Value::as_bool)==Some(true)
        && !result.iter().any(|s|s=="null")
    {
        result.push("null".to_owned());
    }
}

fn parse_unique_or_python(raw:&str)->Result<Option<Value>,BackendError>{
    match parse_unique(raw.as_bytes()){
        Ok(val)=>Ok(Some(val)),
        Err(e) if e.message.contains("duplicate JSON key")=>{
            Err(BackendError::new(502,"malformed tool_call payload (duplicate JSON key)"))
        }
        Err(_)=>{
            let converted=python_literals_to_json(raw);
            if converted==raw{
                return Ok(None);
            }
            match parse_unique(converted.as_bytes()){
                Ok(val)=>Ok(Some(val)),
                Err(e) if e.message.contains("duplicate JSON key")=>{
                    Err(BackendError::new(502,"malformed tool_call payload (duplicate JSON key)"))
                }
                Err(_)=>Ok(None),
            }
        }
    }
}

fn coerce_xml_value(raw:&str,types:&[String])->Result<Value,BackendError>{
    if types.is_empty(){
        if matches!(raw.as_bytes().first(),Some(b'{'|b'[')){
            if let Some(val)=parse_unique_or_python(raw)?{
                return Ok(val);
            }
        }
        return Ok(Value::String(raw.to_owned()));
    }
    for t in types{
        match t.as_str(){
            "string"=>return Ok(Value::String(raw.to_owned())),
            "integer"=>{
                if !raw.is_empty(){
                    if let Ok(v)=raw.parse::<i64>(){
                        return Ok(json!(v));
                    }
                }
            }
            "number"=>{
                if !raw.is_empty(){
                    if let Ok(v)=raw.parse::<f64>(){
                        if v.is_finite(){
                            if v.fract()==0.0
                                && !raw.contains('.')
                                && v>=(i64::MIN as f64)
                                && v<=(i64::MAX as f64)
                            {
                                return Ok(json!(v as i64));
                            }
                            return Ok(json!(v));
                        }
                    }
                }
            }
            "boolean"=>{
                let low=raw.to_ascii_lowercase();
                if low=="true" || low=="1"{return Ok(Value::Bool(true));}
                if low=="false" || low=="0"{return Ok(Value::Bool(false));}
            }
            "null"=>{
                if raw=="null" || raw=="None"{return Ok(Value::Null);}
            }
            "object"|"array"=>{
                if let Some(val)=parse_unique_or_python(raw)?{
                    if (t=="object" && val.is_object()) || (t=="array" && val.is_array()){
                        return Ok(val);
                    }
                }
            }
            _=>{}
        }
    }
    Ok(Value::String(raw.to_owned()))
}

/// Runtime adapter extracts only fully closed explicit `tool_call` markers.
/// Fenced/example JSON and unclosed markers never become executable calls.
fn parse_prompt_call(inner:&str)->Result<Value,BackendError>{
    let bad=|why:&str|BackendError::new(502,format!("malformed tool_call payload ({why})"));
    let text=inner.trim();
    if text.len()>MAX_ARG_BYTES{return Err(bad("arg byte limit"));}
    if let Some(r)=text.strip_prefix("<function="){
        let (n,tail)=r.split_once('>').ok_or_else(||bad("missing function >"))?;
        let n=n.trim().trim_matches('"').trim_matches('\'');
        if !name_valid(n){return Err(bad("invalid function name"));}
        let mut tail=tail.strip_suffix("</function>").ok_or_else(||bad("missing </function>"))?.trim();
        let mut args=Map::new();
        if tail.starts_with('{') && tail.ends_with('}') {
            let val=parse_unique(tail.as_bytes()).map_err(|e|bad(if e.message.contains("duplicate JSON key"){"duplicate JSON key"}else{"invalid inline function JSON"}))?;
            let obj=val.as_object().ok_or_else(||bad("inline function JSON not object"))?;
            return Ok(json!({"function":{"name":n,"arguments":serde_json::to_string(obj).map_err(|_|bad("serialize args"))?}}));
        }
        while !tail.is_empty(){
            let (k_raw,value)=if let Some(r)=tail.strip_prefix("<parameter="){
                r.split_once('>').ok_or_else(||bad("missing parameter >"))?
            }else if let Some(r)=tail.strip_prefix("<parameter "){
                let (attrs,rest)=r.split_once('>').ok_or_else(||bad("missing parameter attr >"))?;
                let a=attrs.trim();
                let k_part=a.strip_prefix("name").and_then(|x|x.trim_start().strip_prefix('=')).ok_or_else(||bad("missing parameter name="))?;
                (k_part,rest)
            }else{
                return Err(bad("expected <parameter=...>"));
            };
            let k=k_raw.trim().trim_matches('"').trim_matches('\'');
            let (v,next)=if let Some(pair)=value.split_once("</parameter>"){
                pair
            }else if !value.contains("<parameter"){
                (value,"")
            }else{
                return Err(bad("missing </parameter>"));
            };
            if k.is_empty()||k.len()>256||args.contains_key(k){return Err(bad("invalid or duplicate parameter key"));}
            let q=v.trim();
            // Preserve raw XML parameter text; ToolContract::sanitize_call performs
            // schema-aware coercion (matching Qwenox toolparse.cpp) so declared
            // "string" parameters are never silently coerced into numbers/booleans/objects.
            args.insert(k.into(),Value::String(q.to_owned()));
            tail=next.trim();
            if args.len()>64{return Err(bad("too many parameters"));}
        }
        return Ok(json!({"_xml_raw":true,"function":{"name":n,"arguments":serde_json::to_string(&args).map_err(|_|bad("serialize args"))?}}));
    }
    let obj=parse_unique(text.as_bytes()).map_err(|e|bad(if e.message.contains("duplicate JSON key"){"duplicate JSON key"}else{"invalid JSON"}))?;
    let f=obj.get("function").unwrap_or(&obj);
    let n=f.get("name").and_then(Value::as_str).filter(|s|name_valid(s)).ok_or_else(||bad("invalid JSON function name"))?;
    let arg=match f.get("arguments").or_else(||f.get("parameters")){
        None|Some(Value::Null)=>json!({}),
        Some(a)=>if let Some(raw)=a.as_str(){parse_unique(raw.as_bytes()).map_err(|_|bad("invalid JSON arguments string"))?}else{a.clone()},
    };
    if !arg.is_object(){return Err(bad("arguments not object"));}
    Ok(json!({"function":{"name":n,"arguments":serde_json::to_string(&arg).map_err(|_|bad("serialize args"))?}}))
}
// Only an explicit terminal control block on its own line can request a
// tool. Fenced/indented/inline code, HTML examples, escaped tags and quoted
// markup stay visible text. No ordinary prompt output is executed server-side.
fn control_line(line:&str)->Option<&str>{let n=line.bytes().take_while(|&b|b==b' ').count();if n<=3&&!line[n..].starts_with('\t'){Some(&line[n..])}else{None}}
fn fence_run(line:&str)->Option<(u8,usize,&str)>{let ch=*line.as_bytes().first()?;if ch!=b'`'&&ch!=b'~'{return None;}let n=line.bytes().take_while(|&b|b==ch).count();if n>=3{Some((ch,n,&line[n..]))}else{None}}
fn update_inline_code(line:&str,inline:&mut Option<usize>){let b=line.as_bytes();let mut i=0;while i<b.len(){if b[i]!=b'`'{i+=1;continue;}let start=i;while i<b.len()&&b[i]==b'`'{i+=1;}let mut slash=0;let mut k=start;while k>0&&b[k-1]==b'\\'{slash+=1;k-=1;}if slash%2!=0{continue;}let n=i-start;match *inline{None=>*inline=Some(n),Some(old) if old==n=>*inline=None,_=>{}}}}
fn update_literal_html(line:&str,html:&mut Option<&'static str>){
    let low=line.to_ascii_lowercase();let mut rest=low.as_str();
    loop{if let Some(close)=*html {let Some(i)=rest.find(close) else{return;};*html=None;rest=&rest[i+close.len()..];continue;}
        let open=[("<!--","-->"),("<pre","</pre>"),("<code","</code>"),("<script","</script>"),("<style","</style>"),("<textarea","</textarea>"),("<xmp","</xmp>")].into_iter().filter_map(|(o,c)|rest.match_indices(o).find(|(i,_)|o=="<!--"||rest.as_bytes().get(i+o.len()).is_none_or(|b|b.is_ascii_whitespace()||*b==b'>')).map(|(i,_)|(i,o.len(),c))).min_by_key(|v|v.0);
        let Some((i,n,close))=open else{return;};*html=Some(close);rest=&rest[i+n..];
    }
}
/// On a tool-enabled response only the model's leading reasoning stage is
/// protocol. Interleaved literal <think> examples and every byte of visible
/// layout are kept intact; otherwise trimming four-space Markdown indentation
/// would turn a displayed example into an executable control block.
pub(crate) fn split_tool_reasoning(text:&str)->(String,String){
    let mut lead=text;
    while let Some(i)=lead.find('\n'){if !lead[..i].trim().is_empty(){break;}lead=&lead[i+1..];}
    if let Some(t)=control_line(lead).and_then(|x|x.strip_prefix("<think>")){
        if let Some((reason,visible))=t.split_once("</think>"){return(reason.trim().into(),visible.into());}
        return(t.trim().into(),String::new());
    }
    (String::new(),text.into())
}
fn parse_control_span(after_open:&str)->Result<(Value,usize),BackendError>{
    const CLOSE:&str="</tool_call>";
    let bad=||BackendError::new(502,"incomplete, malformed or ambiguous terminal tool_call control block");
    let payload=after_open.trim_start_matches(|c:char|c.is_ascii_whitespace());let lead=after_open.len()-payload.len();if lead>MAX_ARG_BYTES{return Err(bad());}
    let cap=payload.floor_char_boundary(payload.len().min(MAX_ARG_BYTES+1));let bounded=&payload[..cap];
    // Parse an exact JSON value before looking for the closing tag: raw
    // arguments may contain a literal `</tool_call>` inside a JSON string.
    let consumed=if bounded.starts_with('{'){
        let mut d=serde_json::Deserializer::from_str(bounded).into_iter::<Unique>();match d.next(){Some(Ok(Unique(v))) if v.is_object()=>d.byte_offset(),_=>return Err(bad())}
    }else if bounded.starts_with("<function="){
        let mut found=None;
        for (pos,_) in bounded.match_indices("</function>"){
            let end=pos+"</function>".len();
            if bounded[end..].trim_start_matches(|c:char|c.is_ascii_whitespace()).starts_with(CLOSE){
                found=Some(end);
                break;
            }
        }
        found.or_else(||bounded.find("</function>").map(|n|n+"</function>".len())).ok_or_else(bad)?
    }else{return Err(bad());};
    if consumed==0||consumed>MAX_ARG_BYTES{return Err(bad());}
    let gap=&payload[consumed..];let closing=gap.trim_start_matches(|c:char|c.is_ascii_whitespace());
    if lead+consumed+gap.len()-closing.len()>MAX_ARG_BYTES{return Err(bad());}
    let rest=closing.strip_prefix(CLOSE).ok_or_else(bad)?;
    // Closing tag has to end its physical line, or immediately precede another `<tool_call>`
    // in a batched parallel tool-call turn. Trailing prose remains ambiguous and rejected.
    let eol=rest.find('\n').map(|n|n+1).unwrap_or(rest.len());
    let after_close = rest[..eol].trim_start();
    let consumed_tail = if after_close.is_empty() {
        after_open.len() - rest.len() + eol
    } else if after_close.starts_with("<tool_call>") {
        let lead_sp = rest[..eol].len() - after_close.len();
        after_open.len() - rest.len() + lead_sp
    } else {
        return Err(bad());
    };
    let call=parse_prompt_call(&payload[..consumed])?;
    Ok((call, consumed_tail))
}
pub(crate) fn try_extract_terminal_tool_calls(tail:&str)->Option<Vec<Value>>{
    let mut rest=tail;let mut calls=Vec::new();
    while !rest.is_empty(){
        let trimmed=rest.trim_start_matches(|c:char|c.is_ascii_whitespace());
        if trimmed.is_empty(){break;}
        let after_open=trimmed.strip_prefix("<tool_call>")?;
        let (call,used)=parse_control_span(after_open).ok()?;
        calls.push(call);
        if calls.len()>MAX_TOOLS{return None;}
        rest=&after_open[used..];
    }
    if calls.is_empty(){None}else{Some(calls)}
}
fn find_inline_tool_candidates(line:&str,mut inline:Option<usize>,mut html:Option<&'static str>)->Vec<usize>{
    let mut hits=Vec::new();let b=line.as_bytes();let mut i=0;
    while i<b.len(){
        if let Some(close)=html{
            let low=line[i..].to_ascii_lowercase();
            if let Some(off)=low.find(close){html=None;i+=off+close.len();continue;}
            break;
        }
        if b[i]==b'`'{
            let start=i;while i<b.len()&&b[i]==b'`'{i+=1;}
            let mut slash=0;let mut k=start;while k>0&&b[k-1]==b'\\'{slash+=1;k-=1;}
            if slash%2==0{
                let n=i-start;
                match inline{None=>inline=Some(n),Some(old) if old==n=>inline=None,_=>{}}
            }
            continue;
        }
        if inline.is_none()&&b[i]==b'<'{
            let mut slash=0;let mut k=i;while k>0&&b[k-1]==b'\\'{slash+=1;k-=1;}
            if slash%2==0{
                if line[i..].starts_with("<tool_call>"){
                    hits.push(i);
                    i+="<tool_call>".len();
                    continue;
                }
                let low=line[i..].to_ascii_lowercase();
                let open=[("<!--","-->"),("<pre","</pre>"),("<code","</code>"),("<script","</script>"),("<style","</style>"),("<textarea","</textarea>"),("<xmp","</xmp>")];
                if let Some((o,c))=open.into_iter().find(|(o,_)|low.starts_with(o)&&(*o=="<!--"||low.as_bytes().get(o.len()).is_none_or(|c|c.is_ascii_whitespace()||*c==b'>'))){
                    html=Some(c);
                    i+=o.len();
                    continue;
                }
            }
        }
        i+=1;
    }
    hits
}
pub(crate) fn strict_prompt_extract(text:&str)->Result<(String,Vec<Value>),BackendError>{
    if text.len()>MAX_TEXT_BYTES{return Err(BackendError::new(502,"tool response byte limit"));}
    let mut cursor=0;let mut visible=String::new();let mut calls=Vec::new();let mut fence:Option<(u8,usize)>=None;let mut inline=None;let mut html=None;
    while cursor<text.len(){let tail=&text[cursor..];let n=tail.find('\n').map(|i|i+1).unwrap_or(tail.len());let line=&tail[..n];let ctl=control_line(line);
        if let Some((ch,count))=fence {
            if let Some((end,k,trail))=ctl.and_then(fence_run){if end==ch&&k>=count&&trail.trim().is_empty(){fence=None;}}
            visible.push_str(line);cursor+=n;continue;
        }
        if inline.is_none()&&html.is_none(){
            if let Some((ch,count,_))=ctl.and_then(fence_run){if !calls.is_empty(){return Err(BackendError::new(502,"visible content after terminal tool control block"));}fence=Some((ch,count));visible.push_str(line);cursor+=n;continue;}
            if let Some(c)=ctl.filter(|v|v.starts_with("<tool_call>")){
                let open=cursor+line.len()-c.len()+"<tool_call>".len();let (call,used)=parse_control_span(&text[open..])?;
                calls.push(call);if calls.len()>MAX_TOOLS{return Err(BackendError::new(502,"too many tool calls"));}cursor=open+used;continue;
            }
            if calls.is_empty()&&ctl.is_some_and(|c|!c.starts_with('>'))&&line.contains("<tool_call>"){
                let mut matched_inline=false;
                for pos in find_inline_tool_candidates(line,inline,html){
                    if let Some(parsed)=try_extract_terminal_tool_calls(&text[cursor+pos..]){
                        visible.push_str(&line[..pos]);
                        calls.extend(parsed);
                        cursor=text.len();
                        matched_inline=true;
                        break;
                    }
                }
                if matched_inline{break;}
            }
        }
        if !calls.is_empty()&&!line.trim().is_empty(){return Err(BackendError::new(502,"visible content after terminal tool control block"));}
        if html.is_some(){update_literal_html(line,&mut html);}else{
            let had_inline=inline.is_some();update_inline_code(line,&mut inline);
            if !had_inline&&inline.is_none(){update_literal_html(line,&mut html);}
        }
        visible.push_str(line);cursor+=n;
    }
    Ok((if calls.is_empty(){visible}else{visible.trim().to_owned()},calls))
}

/// Live incremental event emitted while streaming Qwen4 XML `<tool_call>` blocks.
#[derive(Debug,Clone,PartialEq,Eq)]
pub(crate) enum LiveToolEvent{
    Start{index:usize,id:String,name:String},
    ArgsDelta{index:usize,partial_json:String},
    End{index:usize,call_obj:Value},
}

#[derive(Debug,Clone,PartialEq,Eq)]
enum XmlStreamState{
    SeekCall,
    SeekFunction,
    SeekParamOrEnd,
    InStringParam{started_value:bool},
    InTypedParam{key:String,raw:String},
    SeekToolClose,
}

/// Incremental Qwen4 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
/// streamer modeled on Qwenox `toolparse.cpp` streaming delivery.
///
/// - Declared `"string"` parameters (e.g. `code`, `command`, `content`, `description`)
///   stream token-by-token as valid escaped JSON fragments (`input_json_delta` / `arguments`).
/// - Non-string parameters (`integer`/`number`/`boolean`/`array`/`object`) buffer only that
///   individual parameter until `</parameter>`, apply `coerce_xml_value`, and emit live.
/// - Non-XML JSON `<tool_call>{"name":...}` or undeclared tools cleanly disable streaming
///   before emitting any `Start` event so the existing terminal extractor handles them identically.
pub(crate) struct LiveXmlToolStreamer{
    state:XmlStreamState,
    buf:String,
    disabled:bool,
    failed:Option<String>,
    started_any:bool,
    cur_index:usize,
    cur_id:String,
    cur_name:String,
    cur_args:String,
    cur_param_count:usize,
    cur_seen_keys:BTreeSet<String>,
    used_ids:BTreeSet<String>,
    emitted_count:usize,
}

/// Strip at most one trailing XML formatting newline (`\r\n` or `\n`) before `</parameter>`,
/// preserving meaningful trailing spaces/tabs and extra blank lines.
fn strip_one_xml_newline(s:&str)->&str{
    s.strip_suffix("\r\n").or_else(||s.strip_suffix('\n')).unwrap_or(s)
}

fn json_escape_inner(s:&str)->String{
    let mut out=String::with_capacity(s.len()+8);
    for ch in s.chars(){
        match ch{
            '"'=>out.push_str("\\\""),
            '\\'=>out.push_str("\\\\"),
            '\n'=>out.push_str("\\n"),
            '\r'=>out.push_str("\\r"),
            '\t'=>out.push_str("\\t"),
            c if (c as u32) < 0x20 =>{
                use std::fmt::Write as _;
                let _=write!(out,"\\u{:04x}",c as u32);
            }
            c=>out.push(c),
        }
    }
    out
}

/// Returns how many leading bytes of `s` are guaranteed NOT to overlap with a partial
/// `</parameter>` close tag or trailing ASCII whitespace that might precede `</parameter>`.
fn safe_string_flush_len(s:&str)->usize{
    const CLOSE:&str="</parameter>";
    let bytes=s.as_bytes();
    let mut end=bytes.len();
    let max_suf=bytes.len().min(CLOSE.len()-1);
    for k in (1..=max_suf).rev(){
        if s.ends_with(&CLOSE[..k]){
            end=bytes.len()-k;
            break;
        }
    }
    while end>0 && bytes[end-1].is_ascii_whitespace(){
        end-=1;
    }
    s.floor_char_boundary(end)
}

impl LiveXmlToolStreamer{
    pub fn new()->Self{
        Self{
            state:XmlStreamState::SeekCall,
            buf:String::new(),
            disabled:false,
            failed:None,
            started_any:false,
            cur_index:0,
            cur_id:String::new(),
            cur_name:String::new(),
            cur_args:String::new(),
            cur_param_count:0,
            cur_seen_keys:BTreeSet::new(),
            used_ids:BTreeSet::new(),
            emitted_count:0,
        }
    }
    fn fail(&mut self,reason:impl Into<String>){
        self.disabled=true;
        if self.started_any && self.failed.is_none(){
            self.failed=Some(reason.into());
        }
    }
    pub fn failure(&self)->Option<&str>{self.failed.as_deref()}
    pub fn has_started(&self)->bool{self.started_any}
    pub fn is_active_call(&self)->bool{
        matches!(
            self.state,
            XmlStreamState::SeekParamOrEnd
                | XmlStreamState::InStringParam{..}
                | XmlStreamState::InTypedParam{..}
        )
    }
    pub fn feed(&mut self,chunk:&str,contract:&ToolContract)->Vec<LiveToolEvent>{
        let mut out=Vec::new();
        if self.disabled || chunk.is_empty(){return out;}
        self.buf.push_str(chunk);
        loop{
            match &mut self.state{
                XmlStreamState::SeekCall=>{
                    let trim_n=self.buf.len()-self.buf.trim_start().len();
                    if trim_n>0{self.buf.drain(..trim_n);}
                    if self.buf.is_empty(){break;}
                    const OPEN:&str="<tool_call>";
                    if self.buf.starts_with(OPEN){
                        self.buf.drain(..OPEN.len());
                        self.state=XmlStreamState::SeekFunction;
                        continue;
                    }
                    if OPEN.starts_with(&self.buf){break;}
                    self.fail("visible content after terminal tool control block");
                    break;
                }
                XmlStreamState::SeekFunction=>{
                    let trim_n=self.buf.len()-self.buf.trim_start().len();
                    if trim_n>0{self.buf.drain(..trim_n);}
                    if self.buf.is_empty(){break;}
                    const FN_PRE:&str="<function=";
                    if self.buf.starts_with(FN_PRE){
                        if let Some(gt)=self.buf[FN_PRE.len()..].find('>'){
                            let raw_name=&self.buf[FN_PRE.len()..FN_PRE.len()+gt];
                            let name=raw_name.trim().trim_matches('"').trim_matches('\'').to_owned();
                            self.buf.drain(..FN_PRE.len()+gt+1);
                            if !name_valid(&name) || !contract.can_stream_tool(&name,self.emitted_count){
                                self.fail("malformed or disallowed XML tool_call function");
                                break;
                            }
                            let id=contract.next_call_id(&self.used_ids);
                            self.used_ids.insert(id.clone());
                            self.cur_index=self.emitted_count;
                            self.cur_id=id.clone();
                            self.cur_name=name.clone();
                            self.cur_args.clear();
                            self.cur_args.push('{');
                            self.cur_param_count=0;
                            self.cur_seen_keys.clear();
                            self.started_any=true;
                            out.push(LiveToolEvent::Start{index:self.cur_index,id,name});
                            out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:"{".to_owned()});
                            self.state=XmlStreamState::SeekParamOrEnd;
                            continue;
                        }
                        if self.buf.len()>256{self.fail("XML function header exceeded byte limit");}
                        break;
                    }
                    if FN_PRE.starts_with(&self.buf){break;}
                    self.fail("malformed XML tool_call: expected <function=...>");
                    break;
                }
                XmlStreamState::SeekParamOrEnd=>{
                    let trim_n=self.buf.len()-self.buf.trim_start().len();
                    if trim_n>0{self.buf.drain(..trim_n);}
                    if self.buf.is_empty(){break;}
                    const END_FN:&str="</function>";
                    const P_EQ:&str="<parameter=";
                    const P_SP:&str="<parameter ";
                    if self.buf.starts_with(END_FN){
                        self.buf.drain(..END_FN.len());
                        self.cur_args.push('}');
                        out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:"}".to_owned()});
                        let call_obj=json!({
                            "id":self.cur_id,
                            "type":"function",
                            "function":{
                                "name":self.cur_name,
                                "arguments":self.cur_args,
                            }
                        });
                        out.push(LiveToolEvent::End{index:self.cur_index,call_obj});
                        self.emitted_count+=1;
                        self.state=XmlStreamState::SeekToolClose;
                        continue;
                    }
                    if self.buf.starts_with(P_EQ) || self.buf.starts_with(P_SP){
                        let Some(gt)=self.buf.find('>') else{
                            if self.buf.len()>512{self.fail("XML parameter header exceeded byte limit");}
                            break;
                        };
                        let key_opt=if self.buf.starts_with(P_EQ){
                            Some(self.buf[P_EQ.len()..gt].trim().trim_matches('"').trim_matches('\'').to_owned())
                        }else{
                            let attrs=self.buf[P_SP.len()..gt].trim();
                            attrs.strip_prefix("name")
                                .and_then(|x|x.trim_start().strip_prefix('='))
                                .map(|k|k.trim().trim_matches('"').trim_matches('\'').to_owned())
                        };
                        let Some(key)=key_opt.filter(|k|!k.is_empty() && k.len()<=256) else{
                            self.fail("invalid XML parameter name");
                            break;
                        };
                        self.buf.drain(..gt+1);
                        if self.cur_seen_keys.len()>=64 || !self.cur_seen_keys.insert(key.clone()){
                            self.fail("duplicate or too many XML tool_call parameters");
                            break;
                        }
                        if contract.param_is_strict_string(&self.cur_name,&key){
                            let key_json=serde_json::to_string(&key).unwrap_or_else(|_|"\"\"".to_owned());
                            let prefix=if self.cur_param_count>0{
                                format!(",{key_json}:\"")
                            }else{
                                format!("{key_json}:\"")
                            };
                            self.cur_args.push_str(&prefix);
                            self.cur_param_count+=1;
                            out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:prefix});
                            self.state=XmlStreamState::InStringParam{started_value:false};
                            continue;
                        }else{
                            self.state=XmlStreamState::InTypedParam{key,raw:String::new()};
                            continue;
                        }
                    }
                    if END_FN.starts_with(&self.buf) || P_EQ.starts_with(&self.buf) || P_SP.starts_with(&self.buf){
                        break;
                    }
                    self.fail("unexpected content inside XML tool_call");
                    break;
                }
                XmlStreamState::InStringParam{started_value}=>{
                    const CLOSE:&str="</parameter>";
                    if !*started_value{
                        let trim_n=self.buf.len()-self.buf.trim_start().len();
                        if trim_n>0{self.buf.drain(..trim_n);}
                        if self.buf.is_empty(){break;}
                        if self.buf.starts_with(CLOSE){
                            self.buf.drain(..CLOSE.len());
                            self.cur_args.push('"');
                            out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:"\"".to_owned()});
                            self.state=XmlStreamState::SeekParamOrEnd;
                            continue;
                        }
                        if CLOSE.starts_with(&self.buf){break;}
                        *started_value=true;
                    }
                    if let Some(pos)=self.buf.find(CLOSE){
                        let val_tail=strip_one_xml_newline(&self.buf[..pos]);
                        let mut delta=String::new();
                        if !val_tail.is_empty(){
                            delta.push_str(&json_escape_inner(val_tail));
                        }
                        delta.push('"');
                        self.cur_args.push_str(&delta);
                        out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:delta});
                        self.buf.drain(..pos+CLOSE.len());
                        self.state=XmlStreamState::SeekParamOrEnd;
                        continue;
                    }
                    let flush_n=safe_string_flush_len(&self.buf);
                    if flush_n>0{
                        let esc=json_escape_inner(&self.buf[..flush_n]);
                        self.buf.drain(..flush_n);
                        self.cur_args.push_str(&esc);
                        out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:esc});
                    }
                    break;
                }
                XmlStreamState::InTypedParam{key,raw}=>{
                    const CLOSE:&str="</parameter>";
                    raw.push_str(&self.buf);
                    self.buf.clear();
                    if let Some(pos)=raw.find(CLOSE){
                        let val_str=raw[..pos].trim().to_owned();
                        let rest=raw[pos+CLOSE.len()..].to_owned();
                        let k=std::mem::take(key);
                        self.buf=rest;
                        let types=contract.param_schema_types(&self.cur_name,&k);
                        let coerced=match coerce_xml_value(&val_str,&types){
                            Ok(v)=>v,
                            Err(e)=>{self.fail(e.message);break;}
                        };
                        let key_json=serde_json::to_string(&k).unwrap_or_else(|_|"\"\"".to_owned());
                        let val_json=serde_json::to_string(&coerced).unwrap_or_else(|_|"null".to_owned());
                        let piece=if self.cur_param_count>0{
                            format!(",{key_json}:{val_json}")
                        }else{
                            format!("{key_json}:{val_json}")
                        };
                        self.cur_args.push_str(&piece);
                        self.cur_param_count+=1;
                        out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:piece});
                        self.state=XmlStreamState::SeekParamOrEnd;
                        continue;
                    }
                    if raw.len()>MAX_ARG_BYTES{self.fail("XML tool_call argument byte limit");}
                    break;
                }
                XmlStreamState::SeekToolClose=>{
                    let trim_n=self.buf.len()-self.buf.trim_start().len();
                    if trim_n>0{self.buf.drain(..trim_n);}
                    if self.buf.is_empty(){break;}
                    const CLOSE_TC:&str="</tool_call>";
                    if self.buf.starts_with(CLOSE_TC){
                        self.buf.drain(..CLOSE_TC.len());
                        self.state=XmlStreamState::SeekCall;
                        continue;
                    }
                    if CLOSE_TC.starts_with(&self.buf){break;}
                    self.fail("missing </tool_call> or trailing content after </function>");
                    break;
                }
            }
        }
        out
    }
    /// Close any still-open streamed tool call ONLY when `allow_truncated` is true
    /// (i.e. `finish_reason == "length"`). On normal `stop`, incomplete calls or prior
    /// streaming failures return a 502 error instead of fabricating valid closing braces.
    pub fn finish(&mut self,contract:&ToolContract,allow_truncated:bool)->Result<Vec<LiveToolEvent>,BackendError>{
        if let Some(err)=self.failed.as_deref(){
            return Err(BackendError::new(502,err.to_owned()));
        }
        let mut out=Vec::new();
        if !self.is_active_call(){
            if !allow_truncated && matches!(self.state,XmlStreamState::SeekToolClose|XmlStreamState::SeekFunction){
                return Err(BackendError::new(502,"incomplete XML tool_call stream ended before closing tag"));
            }
            return Ok(out);
        }
        if !allow_truncated{
            return Err(BackendError::new(502,"incomplete XML tool_call stream ended before </function></tool_call>"));
        }
        match &mut self.state{
            XmlStreamState::InStringParam{..}=>{
                let rem=strip_one_xml_newline(&self.buf);
                let mut tail=String::new();
                if !rem.is_empty(){tail.push_str(&json_escape_inner(rem));}
                tail.push_str("\"}");
                self.buf.clear();
                self.cur_args.push_str(&tail);
                out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:tail});
            }
            XmlStreamState::InTypedParam{key,raw}=>{
                raw.push_str(&self.buf);
                self.buf.clear();
                let val_str=raw.trim().to_owned();
                let k=std::mem::take(key);
                let types=contract.param_schema_types(&self.cur_name,&k);
                let coerced=coerce_xml_value(&val_str,&types)?;
                let key_json=serde_json::to_string(&k).unwrap_or_else(|_|"\"\"".to_owned());
                let val_json=serde_json::to_string(&coerced).unwrap_or_else(|_|"null".to_owned());
                let piece=if self.cur_param_count>0{
                    format!(",{key_json}:{val_json}}}")
                }else{
                    format!("{key_json}:{val_json}}}")
                };
                self.cur_args.push_str(&piece);
                out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:piece});
            }
            XmlStreamState::SeekParamOrEnd=>{
                self.cur_args.push('}');
                out.push(LiveToolEvent::ArgsDelta{index:self.cur_index,partial_json:"}".to_owned()});
            }
            _=>{}
        }
        let call_obj=json!({
            "id":self.cur_id,
            "type":"function",
            "function":{
                "name":self.cur_name,
                "arguments":self.cur_args,
            }
        });
        out.push(LiveToolEvent::End{index:self.cur_index,call_obj});
        self.emitted_count+=1;
        self.state=XmlStreamState::SeekCall;
        Ok(out)
    }
}

#[cfg(test)]mod tests{use super::*;
    #[test]fn duplicate_keys_and_hallucinated_tools_fail(){assert!(parse_unique(br#"{"x":1,"x":2}"#).is_err());let tools=[json!({"type":"function","function":{"name":"ping","parameters":{"type":"object"}}})];let c=ToolContract::parse(Some(&tools),None,&[],true).unwrap();assert!(c.sanitize_call(&json!({"function":{"name":"evil","arguments":"{}"}}),&[]).is_err());assert!(c.sanitize_call(&json!({"function":{"name":"ping","arguments":"{\"x\":1,\"x\":2}"}}),&[]).is_err());let call=c.sanitize_call(&json!({"id":"model_id","function":{"name":"ping","arguments":"{}"}}),&[]).unwrap();assert_ne!(call["id"],"model_id");}
    #[test]fn stateless_call_history_requires_exact_pairing(){let a=json!({"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"ping","arguments":"{}"}}]});let good=json!({"role":"tool","tool_call_id":"call_1","content":"pong"});let bad=json!({"role":"tool","tool_call_id":"other","content":"pong"});assert!(validate_history(&[a.clone(),good.clone()]).is_ok());assert!(validate_history(&[a.clone(),bad]).is_err());assert!(validate_history(&[a.clone(),good.clone(),good]).is_err());assert!(validate_history(&[a]).is_err());}
    #[test]fn strict_schema_requires_native_forced_and_supported_subset(){let t=[json!({"type":"function","function":{"name":"ping","strict":true,"parameters":{"type":"object","properties":{"host":{"type":"string"}},"required":["host"],"additionalProperties":false}}})];let c=ToolContract::parse(Some(&t),Some(&json!("required")),&[],false).unwrap();assert_eq!(output_plan(None,&c,false).unwrap().unwrap().forced_tool.as_deref(),Some("ping"));assert!(output_plan(None,&c,true).is_err());let auto=ToolContract::parse(Some(&t),None,&[],false).unwrap();assert!(output_plan(None,&auto,false).is_err());}
    #[test]fn only_complete_explicit_tool_markers(){assert!(strict_prompt_extract(r#"<tool_call>{"name":"ping","arguments":{}}"#).is_err());assert!(strict_prompt_extract("```json\n{\"name\":\"ping\",\"arguments\":{}}\n```").unwrap().1.is_empty());assert!(strict_prompt_extract(r#"前<tool_call>{"name":"ping","arguments":{}}</tool_call>后"#).unwrap().1.is_empty());assert_eq!(strict_prompt_extract("前\n<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>").unwrap().1.len(),1);}
    #[test]fn tool_reasoning_preserves_layout_and_literals(){
        let marker=r#"<tool_call>{"name":"ping","arguments":{}}</tool_call>"#;
        let input=format!("    {marker}");assert_eq!(split_tool_reasoning(&input),(String::new(),input));
        let input=format!("```\n<think>example</think>\n{marker}\n```");assert_eq!(split_tool_reasoning(&input),(String::new(),input));
        let input=format!("<think>plan</think>\n    {marker}");let(reason,visible)=split_tool_reasoning(&input);assert_eq!(reason,"plan");assert!(strict_prompt_extract(&visible).unwrap().1.is_empty());
    }
    #[test]fn tool_examples_controls_and_json_string_delimiters_are_distinct(){
        let marker=r#"<tool_call>{"name":"ping","arguments":{}}</tool_call>"#;
        for input in [format!("```xml\n{marker}\n```"),format!("~~~\n{marker}\n~~~"),format!("````markdown\n```xml\n{marker}\n```\n````"),format!("`here\n{marker}\n`"),format!("    {marker}"),format!("\\{marker}"),format!("<pre>\n{marker}\n</pre>"),format!("<pre\n class=\"example\">\n{marker}\n</pre>"),format!("<!--\n{marker}\n-->"),format!("example `{marker}`"),format!("```\n{marker}")]{let (visible,calls)=strict_prompt_extract(&input).unwrap();assert!(calls.is_empty(),"{input}");assert_eq!(visible,input);}
        let input=r#"<tool_call>{"name":"ping","arguments":{"text":"literal </tool_call> inside"}}</tool_call>"#;let (_,calls)=strict_prompt_extract(input).unwrap();assert_eq!(calls.len(),1);let args:Value=serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();assert_eq!(args["text"],"literal </tool_call> inside");
        assert_eq!(strict_prompt_extract(&format!("hello\n{marker}\n{marker}\n")).unwrap().1.len(),2);assert!(strict_prompt_extract(&format!("{marker}\nexplanation")).is_err());assert!(strict_prompt_extract(&format!("{marker} trailing")).is_err());assert!(strict_prompt_extract(r#"<tool_call>{"name":"ping","arguments":{"x":1,"x":2}}</tool_call>"#).is_err());
        assert_eq!(strict_prompt_extract("<tool_call><function=ping><parameter=host>example</parameter></function></tool_call>").unwrap().1.len(),1);
        let inline_zh = "主人，我在终端里画给你看。<tool_call> <function=run_code> <parameter=code> const html = `<!DOCTYPE html><div>hi</div>`; </parameter> </function> </tool_call>";
        let (vis_zh, calls_zh) = strict_prompt_extract(inline_zh).unwrap();
        assert_eq!(vis_zh, "主人，我在终端里画给你看。");
        assert_eq!(calls_zh.len(), 1);
        assert_eq!(calls_zh[0]["function"]["name"], "run_code");
    }

    #[test]
    fn xml_schema_aware_coercion_preserves_strings_and_converts_python_literals(){
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "run_tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "s_num": {"type": "string"},
                        "s_bool": {"type": "string"},
                        "s_null": {"type": "string"},
                        "s_html": {"type": "string"},
                        "s_json": {"type": "string"},
                        "i_val": {"type": "integer"},
                        "f_val": {"type": "number"},
                        "b_true": {"type": "boolean"},
                        "b_false": {"type": "boolean"},
                        "n_opt": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "obj_py": {"type": "object"},
                        "arr_py": {"type": "array"}
                    }
                }
            }
        })];
        let contract = ToolContract::parse(Some(&tools), None, &[], true).unwrap();
        let xml = concat!(
            "<tool_call><function=run_tool>",
            "<parameter=s_num>123</parameter>",
            "<parameter=s_bool>true</parameter>",
            "<parameter=s_null>null</parameter>",
            "<parameter=s_html><!DOCTYPE html><div>ok</div></parameter>",
            "<parameter=s_json>{\"a\":1,\"b\":true}</parameter>",
            "<parameter=i_val>42</parameter>",
            "<parameter=f_val>3.5</parameter>",
            "<parameter=b_true>True</parameter>",
            "<parameter=b_false>0</parameter>",
            "<parameter=n_opt>None</parameter>",
            "<parameter=obj_py>{\"flag\": True, \"off\": False, \"empty\": None, \"txt\": \"True\"}</parameter>",
            "<parameter=arr_py>[1, True, False, None, \"None\"]</parameter>",
            "<parameter=extra_plain>999</parameter>",
            "<parameter=extra_obj>{\"k\": True}</parameter>",
            "</function></tool_call>"
        );
        let (_, raw_calls) = strict_prompt_extract(xml).unwrap();
        assert_eq!(raw_calls.len(), 1);
        let san = contract.sanitize_call(&raw_calls[0], &[]).unwrap();
        assert!(san.get("_xml_raw").is_none());
        let args: Value = serde_json::from_str(san["function"]["arguments"].as_str().unwrap()).unwrap();
        // String parameters NEVER coerced
        assert_eq!(args["s_num"], json!("123"));
        assert_eq!(args["s_bool"], json!("true"));
        assert_eq!(args["s_null"], json!("null"));
        assert_eq!(args["s_html"], json!("<!DOCTYPE html><div>ok</div>"));
        assert_eq!(args["s_json"], json!("{\"a\":1,\"b\":true}"));
        // Typed non-string parameters coerced cleanly
        assert_eq!(args["i_val"], json!(42));
        assert_eq!(args["f_val"], json!(3.5));
        assert_eq!(args["b_true"], json!(true));
        assert_eq!(args["b_false"], json!(false));
        assert_eq!(args["n_opt"], Value::Null);
        assert_eq!(args["obj_py"], json!({"flag": true, "off": false, "empty": null, "txt": "True"}));
        assert_eq!(args["arr_py"], json!([1, true, false, null, "None"]));
        // Undeclared properties keep safe fallback
        assert_eq!(args["extra_plain"], json!("999"));
        assert_eq!(args["extra_obj"], json!({"k": true}));

        // Duplicate JSON keys inside XML object parameter STILL rejected
        let dup_xml = "<tool_call><function=run_tool><parameter=obj_py>{\"a\":1,\"a\":2}</parameter></function></tool_call>";
        let (_, dup_calls) = strict_prompt_extract(dup_xml).unwrap();
        assert!(contract.sanitize_call(&dup_calls[0], &[]).is_err());

        // Duplicate JSON keys inside XML object with Python literals STILL rejected
        let dup_py_xml = "<tool_call><function=run_tool><parameter=obj_py>{\"a\":True,\"a\":False}</parameter></function></tool_call>";
        let (_, dup_py_calls) = strict_prompt_extract(dup_py_xml).unwrap();
        assert!(contract.sanitize_call(&dup_py_calls[0], &[]).is_err());
    }

    #[test]
    fn live_xml_tool_streamer_emits_incremental_valid_json_byte_for_byte(){
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "run_code",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "description": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "dry_run": {"type": "boolean"}
                    }
                }
            }
        })];
        let contract = ToolContract::parse(Some(&tools), None, &[], true).unwrap();
        let xml = concat!(
            "<tool_call>\n<function=run_code>\n",
            "<parameter=code>\nconst s = \"你好\\n世界\";\nconsole.log(s);\n</parameter>\n",
            "<parameter=timeout>30</parameter>\n",
            "<parameter=dry_run>True</parameter>\n",
            "<parameter=description>测试流式输出</parameter>\n",
            "</function>\n</tool_call>\n",
            "<tool_call><function=run_code><parameter=code>echo ok</parameter></function></tool_call>"
        );
        let mut streamer = LiveXmlToolStreamer::new();
        let mut all_events = Vec::new();
        let mut delta_count_before_first_end = 0usize;
        let mut saw_first_end = false;
        for ch in xml.chars(){
            let mut b = [0u8; 4];
            let evs = streamer.feed(ch.encode_utf8(&mut b), &contract);
            for ev in evs{
                if matches!(ev, LiveToolEvent::ArgsDelta{..}) && !saw_first_end{
                    delta_count_before_first_end += 1;
                }
                if matches!(ev, LiveToolEvent::End{..}){
                    saw_first_end = true;
                }
                all_events.push(ev);
            }
        }
        assert!(streamer.has_started());
        assert!(delta_count_before_first_end > 15, "must stream incrementally before </function>, got {delta_count_before_first_end}");

        let ends: Vec<Value> = all_events.iter().filter_map(|e| match e {
            LiveToolEvent::End{call_obj, ..} => Some(call_obj.clone()),
            _ => None,
        }).collect();
        assert_eq!(ends.len(), 2, "must stream both parallel calls");

        let mut call0_json = String::new();
        for ev in &all_events{
            if let LiveToolEvent::ArgsDelta{index: 0, partial_json} = ev{
                call0_json.push_str(partial_json);
            }
        }
        let parsed0: Value = serde_json::from_str(&call0_json).expect("streamed JSON must be valid");
        assert_eq!(parsed0["code"], json!("const s = \"你好\\n世界\";\nconsole.log(s);"));
        assert_eq!(parsed0["timeout"], json!(30));
        assert_eq!(parsed0["dry_run"], json!(true));
        assert_eq!(parsed0["description"], json!("测试流式输出"));
        assert_eq!(ends[0]["function"]["arguments"], json!(call0_json));

        let parsed1: Value = serde_json::from_str(ends[1]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed1["code"], json!("echo ok"));

        let mut s_json = LiveXmlToolStreamer::new();
        let evs_json = s_json.feed(r#"<tool_call>{"name":"run_code","arguments":{"code":"hi"}}</tool_call>"#, &contract);
        assert!(evs_json.is_empty());
        assert!(!s_json.has_started());
        assert!(s_json.failure().is_none(), "pre-start fallback must not record hard failure");
    }

    #[test]
    fn live_xml_tool_streamer_rejects_partial_failures_trailing_prose_and_preserves_spaces(){
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "run_code",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "cfg": {"type": "object"}
                    }
                }
            }
        })];
        let contract = ToolContract::parse(Some(&tools), None, &[], true).unwrap();

        // 1. Trailing spaces/tabs in string parameter are preserved verbatim.
        let mut s_ws = LiveXmlToolStreamer::new();
        let evs = s_ws.feed(
            "<tool_call><function=run_code><parameter=code>echo hi   \t</parameter></function></tool_call>",
            &contract,
        );
        let call_ws = evs.iter().find_map(|e| match e {
            LiveToolEvent::End{call_obj, ..} => Some(call_obj.clone()),
            _ => None,
        }).unwrap();
        let args_ws: Value = serde_json::from_str(call_ws["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args_ws["code"], json!("echo hi   \t"));
        assert!(contract.validate_emitted_call(&call_ws, &[]).is_ok());

        // 2. Incomplete active call fails on normal stop, closes only when allow_truncated=true.
        let mut s_inc = LiveXmlToolStreamer::new();
        let _ = s_inc.feed("<tool_call><function=run_code><parameter=code>partial", &contract);
        assert!(s_inc.has_started());
        assert!(s_inc.is_active_call());
        assert_eq!(s_inc.finish(&contract, false).unwrap_err().status, 502);
        let closed = s_inc.finish(&contract, true).unwrap();
        assert!(closed.iter().any(|e| matches!(e, LiveToolEvent::End{..})));

        // 3. Trailing visible prose after </tool_call> sets hard failure.
        let mut s_trail = LiveXmlToolStreamer::new();
        let _ = s_trail.feed(
            "<tool_call><function=run_code><parameter=code>ok</parameter></function></tool_call> Done!",
            &contract,
        );
        assert!(s_trail.has_started());
        assert!(s_trail.failure().is_some());
        assert_eq!(s_trail.finish(&contract, true).unwrap_err().status, 502);

        // 4. Duplicate parameter key after Start sets hard failure.
        let mut s_dup_p = LiveXmlToolStreamer::new();
        let _ = s_dup_p.feed(
            "<tool_call><function=run_code><parameter=code>a</parameter><parameter=code>b</parameter></function></tool_call>",
            &contract,
        );
        assert!(s_dup_p.has_started());
        assert!(s_dup_p.failure().is_some());
        assert_eq!(s_dup_p.finish(&contract, false).unwrap_err().status, 502);

        // 5. Duplicate JSON key inside typed object parameter sets hard failure.
        let mut s_dup_j = LiveXmlToolStreamer::new();
        let _ = s_dup_j.feed(
            r#"<tool_call><function=run_code><parameter=cfg>{"a":1,"a":2}</parameter></function></tool_call>"#,
            &contract,
        );
        assert!(s_dup_j.has_started());
        assert!(s_dup_j.failure().is_some());

        // 6. Missing </tool_call> after </function> fails on stop.
        let mut s_unclosed = LiveXmlToolStreamer::new();
        let _ = s_unclosed.feed(
            "<tool_call><function=run_code><parameter=code>ok</parameter></function>",
            &contract,
        );
        assert!(s_unclosed.has_started());
        assert_eq!(s_unclosed.finish(&contract, false).unwrap_err().status, 502);

        // 7. validate_emitted_call rejects duplicate JSON keys and undeclared tools.
        assert!(contract.validate_emitted_call(&json!({"function":{"name":"evil","arguments":"{}"}}), &[]).is_err());
        assert!(contract.validate_emitted_call(&json!({"function":{"name":"run_code","arguments":"{\"a\":1,\"a\":2}"}}), &[]).is_err());
    }
}
