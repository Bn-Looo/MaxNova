//! Read-only capacity OS probe codec for a bounded private child of the same
//! candidate executable. No native workers, GPU devices, data profiles or
//! persistent settings are touched.
use serde::{Deserialize,Serialize};
use crate::capacity_admission::{Fault,HostCapacity,HostSource};
use crate::capacity_dxgi::DxgiPhysicalRow;
#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct OsWire {
    schema:String,pid:u32,total_physical:u64,available_physical:u64,
    commit_limit:u64,commit_charged:u64,rows:Vec<AdapterWire>,wddm:Vec<(String,Option<u64>)>,
}
#[derive(Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterWire {
    name:String,vendor:u16,device:u16,subsystem:u32,luid:[u8;8],software:bool,
    reported_dedicated:u64,reported_shared:u64,
}
impl From<DxgiPhysicalRow> for AdapterWire{
    fn from(v:DxgiPhysicalRow)->Self{Self{name:v.name,vendor:v.vendor,device:v.device,subsystem:v.subsystem,luid:v.luid,software:v.software,
        reported_dedicated:v.reported_dedicated,reported_shared:v.reported_shared}}
}
impl From<AdapterWire> for DxgiPhysicalRow{
    fn from(v:AdapterWire)->Self{Self{name:v.name,vendor:v.vendor,device:v.device,subsystem:v.subsystem,luid:v.luid,software:v.software,
        reported_dedicated:v.reported_dedicated,reported_shared:v.reported_shared}}
}
#[derive(Debug)]
pub struct ObservedOs{
    pub host:HostCapacity,pub rows:Vec<DxgiPhysicalRow>,pub wddm:Vec<(String,Option<u64>)>
}
pub fn collect_readonly_json(pid:u32)->Result<String,Fault>{
    // A shell caller choosing an arbitrary PID is not the candidate's
    // checked private child. Keep parent/target process handles alive here.
    let owner=crate::capacity_probe_owner::verify(pid)?;
    let h=crate::capacity_admission::sample_host_capacity().ok_or(Fault::Missing)?;
    if h.source!=HostSource::WindowsPerformanceInfo{return Err(Fault::Missing);}
    let rows=crate::capacity_dxgi::adapter_rows()?;
    let prefix=format!("pid_{pid}_");
    let wddm=crate::capacity_wddm::query_process_committed()?.into_iter()
        .filter(|(n,_)|n.to_ascii_lowercase().starts_with(&prefix)).collect::<Vec<_>>();
    if rows.len()>32||wddm.len()>128{return Err(Fault::Missing);}
    let v=OsWire{schema:"maxnova-capacity-os-v1".to_owned(),pid,total_physical:h.total_physical,
        available_physical:h.available_physical,commit_limit:h.commit_limit,commit_charged:h.commit_charged,
        rows:rows.into_iter().map(Into::into).collect(),wddm};
    let out=serde_json::to_string(&v).map_err(|_|Fault::Missing)?;
    if out.len()>32768||!owner.live(){return Err(Fault::WrongWorker);}
    Ok(out)
}
pub fn parse_readonly_json(pid:u32,raw:&str)->Result<ObservedOs,Fault>{
    if pid==0||raw.len()>32768{return Err(Fault::WrongWorker);}
    let v:OsWire=serde_json::from_str(raw).map_err(|_|Fault::Missing)?;
    if v.schema!="maxnova-capacity-os-v1"||v.pid!=pid||v.rows.len()>32||v.wddm.len()>128{return Err(Fault::WrongWorker);}
    let h=HostCapacity{total_physical:v.total_physical,available_physical:v.available_physical,commit_limit:v.commit_limit,
        commit_charged:v.commit_charged,source:HostSource::WindowsPerformanceInfo};
    if !h.valid(){return Err(Fault::Missing);}
    let prefix=format!("pid_{pid}_");
    if v.wddm.iter().any(|(n,_)|n.len()>160||!n.to_ascii_lowercase().starts_with(&prefix)){
        return Err(Fault::WrongWorker);
    }
    if v.rows.iter().any(|r|r.name.len()>512){return Err(Fault::Missing);}
    Ok(ObservedOs{host:h,rows:v.rows.into_iter().map(Into::into).collect(),wddm:v.wddm})
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn probe_receipt_is_exact_local_pid_not_simulation(){
        let good=r#"{"schema":"maxnova-capacity-os-v1","pid":2345,"total_physical":100,"available_physical":50,"commit_limit":200,"commit_charged":100,"rows":[],"wddm":[["pid_2345_luid_0x00000000_0x00010608_phys_0",10]]}"#;
        assert_eq!(parse_readonly_json(2345,good).unwrap().host.commit_available(),Some(100));
        assert!(parse_readonly_json(2346,good).is_err());
        assert!(parse_readonly_json(2345,&good.replace("pid_2345_","pid_23456_")).is_err());
        assert!(parse_readonly_json(2345,&good.replace("\"available_physical\":50","\"available_physical\":101")).is_err());
        assert!(parse_readonly_json(2345,&good.replace("\"pid\":2345","\"pid\":2345,\"pid\":2345")).is_err());
        #[cfg(not(windows))]
        assert!(collect_readonly_json(2345).is_err()); // no false Windows reading on Linux
    }
}
