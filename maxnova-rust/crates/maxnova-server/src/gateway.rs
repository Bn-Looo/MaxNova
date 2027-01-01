//! Resolve user-facing IDs to a single loadable artifact. Never accept model paths from a
//! remote request, choose a different quantization, or pick the first of duplicate basenames.
use crate::backend::BackendError;
use maxnova_core::models::LocalModelInfo;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use serde_json::{json, Value};
use sha2::{Digest,Sha256};

#[derive(Default)]
pub(crate) struct Registry(BTreeMap<String, BTreeSet<String>>);
impl Registry {
    pub fn new(models: &[LocalModelInfo], profiles: &Value, running: &str) -> Self {
        let mut out = Self::default();
        let mut add = |id: &str, path: &str| {
            if !id.is_empty() && !path.is_empty() {
                out.0.entry(id.to_owned()).or_default().insert(path.to_owned());
            }
        };
        let mut known = BTreeSet::new();
        for m in models.iter().filter(|m| m.loadable) {
            known.insert(m.path.as_str());
            add(&m.name, &m.path);
        }
        if !running.is_empty() {
            known.insert(running);
            if let Some(id) = Path::new(running).file_name().and_then(|n| n.to_str()) {
                add(id, running);
            }
        }
        for p in profiles["profiles"].as_array().into_iter().flatten() {
            let (Some(id),Some(path)) = (p["id"].as_str(),p["model_path"].as_str()) else {continue};
            if known.contains(path) {add(&format!("profile:{id}"),path);}
        }
        // Only ambiguous basenames need a stable, opaque per-path ID; it is
        // not a model-weight digest or license/quality attestation. LAN may
        // resolve it without publishing any OS path or profile identity.
        let aliases=known.into_iter().filter(|p|Path::new(p).file_name().and_then(|n|n.to_str()).is_none_or(|name|!out.0.get(name).is_some_and(|v|v.len()==1&&v.contains(*p)))).map(str::to_owned).collect::<Vec<_>>();
        for path in aliases{out.0.entry(Self::opaque_id(&path)).or_default().insert(path);}
        out
    }
    fn opaque_id(path:&str)->String{format!("model-{:x}",Sha256::digest(path.as_bytes()))}
    pub fn public_id(&self,path:&str)->String{
        let name=Path::new(path).file_name().and_then(|x|x.to_str()).unwrap_or("MaxNova");
        if self.0.get(name).is_some_and(|v|v.len()==1&&v.contains(path)){name.to_owned()}
        else{Self::opaque_id(path)}
    }
    pub fn list(&self) -> Value {
        json!({"object":"list","data":self.0.iter().filter(|(_,v)| v.len()==1).map(|(id,_)|
            json!({"id":id,"object":"model","owned_by":"MaxNova"})).collect::<Vec<_>>()})
    }
    pub fn resolve(&self, requested: &str) -> Result<String,BackendError> {
        let paths = self.0.get(requested).ok_or_else(|| BackendError::not_found("unknown or unavailable model; list /v1/models"))?;
        if paths.len() != 1 {return Err(BackendError::new(409,"ambiguous model ID; select a unique model-... or profile:<id> alias"));}
        Ok(paths.iter().next().expect("nonempty set checked").clone())
    }
}

/// Local control model selection. The exact path must additionally resolve
/// through EngineManager's current loadable registry under its native gate.
#[derive(Debug)]pub(crate) struct SelectionInput{pub profile:String,pub mode:String,pub path:String,pub apply_reload:bool,pub wait:bool}
fn parse_common(body:&Value,allowed:&[&str])->Result<(String,String,bool,bool),BackendError>{
    let o=body.as_object().ok_or_else(||BackendError::bad_request("selection requires a JSON object"))?;
    if o.keys().any(|k|!allowed.contains(&k.as_str())){return Err(BackendError::bad_request("unknown selection field (only model/mode and explicit profile binding are allowed)"));}
    let id=o.get("expected_profile_id").and_then(Value::as_str).filter(|v|!v.is_empty()&&v.len()<=128&&v.trim()==*v&&!v.chars().any(char::is_control)).ok_or_else(||BackendError::bad_request("explicit expected_profile_id required"))?;
    let mode=o.get("mode").and_then(Value::as_str).filter(|m|matches!(*m,"igpu"|"egpu"|"auto"|"dual_gguf"|"dual"|"exl3")).ok_or_else(||BackendError::bad_request("explicit recognized mode required"))?;
    let flag=|key:&str,default|match o.get(key){None=>Ok(default),Some(Value::Bool(v))=>Ok(*v),_=>Err(BackendError::bad_request(format!("{key} must be boolean")))};
    let apply=flag("apply_reload",true)?;let wait=flag("wait",false)?;if wait&&!apply{return Err(BackendError::bad_request("wait requires apply_reload"));}Ok((id.into(),mode.into(),apply,wait))
}
impl SelectionInput{
    pub fn parse(body:&Value)->Result<Self,BackendError>{
        let(profile,mode,apply_reload,wait)=parse_common(body,&["expected_profile_id","mode","model_path","model","apply_reload","wait"])?;
        let parse_path=|k:&str|->Result<Option<String>,BackendError>{match body.get(k){None=>Ok(None),Some(Value::String(p)) if !p.is_empty()&&p.len()<=4096&&p.trim()==p&&!p.chars().any(char::is_control)=>Ok(Some(p.clone())),_=>Err(BackendError::bad_request("invalid exact model path"))}};
        let(a,b)=(parse_path("model_path")?,parse_path("model")?);if a.is_some()&&b.is_some()&&a!=b{return Err(BackendError::bad_request("conflicting model_path and model aliases"));}
        let path=a.or(b).ok_or_else(||BackendError::bad_request("registered model_path required"))?;Ok(Self{profile,mode,path,apply_reload,wait})
    }
    pub fn parse_mode(body:&Value)->Result<(String,String,bool,bool),BackendError>{parse_common(body,&["expected_profile_id","mode","apply_reload","wait"])}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn m(path: &str, ready: bool) -> LocalModelInfo {
        LocalModelInfo {name:"same.gguf".into(),path:path.into(),format:"gguf".into(),
        arch:None,embd:None,size_gb:0.1,loadable:ready,shards:1,stage:String::new(),note:None}
    }
    #[test] fn ambiguous_names_are_not_silently_substituted() {
        let r=Registry::new(&[m("/a/same.gguf",true),m("/b/same.gguf",true),m("/c/same.gguf",false)],
            &json!({"profiles":[{"id":"b","model_path":"/b/same.gguf"},{"id":"c","model_path":"/c/same.gguf"}]}),"");
        assert_eq!(r.resolve("same.gguf").unwrap_err().status,409);
        assert_eq!(r.resolve("profile:b").unwrap(),"/b/same.gguf");
        assert_eq!(r.resolve("profile:c").unwrap_err().status,404);
        assert_eq!(r.resolve("/a/same.gguf").unwrap_err().status,404);
        let a=r.public_id("/a/same.gguf");let b=r.public_id("/b/same.gguf");assert_ne!(a,b);assert_eq!(r.resolve(&a).unwrap(),"/a/same.gguf");assert_eq!(r.resolve(&b).unwrap(),"/b/same.gguf");assert!(!a.contains('/'));assert_eq!(r.list()["data"].as_array().unwrap().len(),3);
    }
}
