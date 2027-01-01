//! Strict R6 wire adapters. These do not establish the caller's ownership;
//! caller must read via the original owned socket, bind WorkerKey from held
//! process/epoch and timestamp receipt locally. No raw client supplied JSON.
use crate::capacity_admission::{PageSnapshot,SlotPages,WorkerKey,Fault};
use crate::model_budget::InfoReceipt;
use serde::Deserialize;
use std::collections::BTreeSet;

const MAX_WIRE:usize=64*1024;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Slot {
    slot:u32,busy:bool,stage:String,req:i64,tokens:u64,prompt_tokens:u64,
    mapped_pages:u64,mapped_tokens:u64,shared_pages:u64,exclusive_pages:u64,
    reserved_pages:u64,max_tokens:u32,mtp_live:bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoints{enabled:bool,states:u32,cap:u32,nodes:u32,pinned_pages:u64}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    ts_ms:u64,paged:bool,page_tokens:u32,nslots:u8,slot_ctx:u32,
    pool_pages:u64,pool_tokens:u64,used_pages:u64,used_tokens:u64,free_pages:u64,free_tokens:u64,
    active_pages:u64,active_tokens:u64,idle_slot_pages:u64,idle_slot_tokens:u64,
    rckpt_only_pages:u64,rckpt_only_tokens:u64,shared_pages:u64,shared_tokens:u64,
    rckpt_pinned_pages:u64,rckpt_pinned_tokens:u64,reserved_pages:u64,reserved_tokens:u64,
    cow_count:u64,kv_type:String,mtp_kv_type:String,rckpt:Checkpoints,slots:Vec<Slot>
}
/// R6 paged KV only. Linear KV has different semantics and cannot be
/// advertised as page-backed concurrent capacity. This validates all
/// redundant numeric geometry and the exact INFO identity. It is not proof
/// of native allocator success or of a future >8-slot backend.
pub fn parse_r6_kvstat(worker:WorkerKey,info:InfoReceipt,line:&str)->Result<PageSnapshot,Fault>{
    parse_kvstat_with_slot_limit(worker,info,line,8)
}
/// Invoked only after explicit experimental native negotiation. The public
/// R6 parser stays capped at 8 independently of requested/configured limits.
pub fn parse_kvstat_with_slot_limit(worker:WorkerKey,info:InfoReceipt,line:&str,max:u8)->Result<PageSnapshot,Fault>{
    if !(1..=16).contains(&max){return Err(Fault::PageGeometry);}

    if line.len()>MAX_WIRE || line.contains('\n') || line.contains('\r'){return Err(Fault::PageGeometry);}
    let w:Wire=serde_json::from_str(line.strip_prefix("KV ").ok_or(Fault::PageGeometry)?).map_err(|_|Fault::PageGeometry)?;
    if !w.paged || w.page_tokens!=256 || u32::from(w.nslots)!=info.slots ||
        w.nslots==0 || w.nslots>max || w.slot_ctx!=info.slot_context_tokens
        || w.pool_tokens!=info.pool_tokens || w.rckpt.pinned_pages!=w.rckpt_pinned_pages ||
        w.rckpt.states>w.rckpt.cap || (!w.rckpt.enabled&&(w.rckpt.states!=0||w.rckpt.nodes!=0||w.rckpt_pinned_pages!=0)) ||
        !matches!(w.kv_type.as_str(),"q8"|"q8v4"|"nvfp4"|"bf16"|"fp16"|"fp32") ||
        !matches!(w.mtp_kv_type.as_str(),""|"off"|"none"|"q8"|"nvfp4"|"bf16"|"fp16"|"fp32") {
        return Err(Fault::PageGeometry)
    }
    let p=u64::from(w.page_tokens);
    for (pages,tokens) in [
        (w.pool_pages,w.pool_tokens),(w.used_pages,w.used_tokens),(w.free_pages,w.free_tokens),
        (w.active_pages,w.active_tokens),(w.idle_slot_pages,w.idle_slot_tokens),
        (w.rckpt_only_pages,w.rckpt_only_tokens),(w.shared_pages,w.shared_tokens),
        (w.rckpt_pinned_pages,w.rckpt_pinned_tokens),(w.reserved_pages,w.reserved_tokens)
    ] {
        if pages.checked_mul(p)!=Some(tokens){return Err(Fault::PageGeometry);}
    }
    // These fields are diagnostics, not sampled headroom.
    let _diagnostic_cow=w.cow_count;
    // Native slot request IDs are signed (request may be 0 before use).
    // Match actual active positive IDs only; prevent duplicate active slots.
    let mut active_ids=BTreeSet::new();
    let mut slots=Vec::with_capacity(w.slots.len().min(16));
    for s in w.slots {
        let busy_stage=matches!(s.stage.as_str(),"prefill"|"decode"|"busy");
        let idle_stage=matches!(s.stage.as_str(),"empty"|"cached");
        if (s.busy&&(!busy_stage||s.req<=0||!active_ids.insert(s.req))) || (!s.busy&&!idle_stage)
            || s.max_tokens!=w.slot_ctx || s.tokens>u64::from(w.slot_ctx)
            || s.prompt_tokens>u64::from(w.slot_ctx) || s.mapped_pages.checked_mul(p)!=Some(s.mapped_tokens) ||
            s.mtp_live&&!info.mtp_available {return Err(Fault::PageGeometry);}
        slots.push(SlotPages{slot:s.slot,busy:s.busy,mapped:s.mapped_pages,
            shared:s.shared_pages,exclusive:s.exclusive_pages,reserved:s.reserved_pages});
    }
    let result=PageSnapshot{worker,source_ms:w.ts_ms,page_tokens:w.page_tokens,slots_count:w.nslots,slot_ctx:w.slot_ctx,
        pool:w.pool_pages,used:w.used_pages,free:w.free_pages,active:w.active_pages,idle:w.idle_slot_pages,
        checkpoint_only:w.rckpt_only_pages,shared:w.shared_pages,pinned:w.rckpt_pinned_pages,
        reserved:w.reserved_pages,slots};
    result.validate().then_some(result).ok_or(Fault::PageGeometry)
}

#[cfg(test)]
mod tests{
    use super::*;
    use serde_json::Value;
    fn worker()->WorkerKey{WorkerKey{epoch:1,pid:2345,launch_nonce:[7;16]}}
    fn info()->InfoReceipt{InfoReceipt::parse("I 1 0 4096 8 0 1 0 0 0 4 4096 1 1 16384 1").unwrap()}
    fn native()->String{
        // Generated by compiled actual native compute_paged_breakdown and
        // serializer using synthetic pages. No GPU or real weight/model.
        include_str!("../../../../qa/v6/capacity/native_kv_geometry.json").to_owned()
    }
    #[test]fn exact_native_geometry_wire(){
        let x=parse_r6_kvstat(worker(),info(),&format!("KV {}",native())).unwrap();
        assert_eq!((x.pool,x.used,x.free,x.shared,x.reserved),(64,12,52,4,12));
        assert_eq!(x.slots[0].exclusive,4);assert!(x.slots[0].busy);
    }
    #[test]fn rejects_duplicate_unknown_types_and_truncation(){
        let s=native();
        for bad in [
            s.replace("\"pool_pages\":64","\"pool_pages\":64,\"pool_pages\":64"),
            s.replace("\"pool_pages\":64","\"pool_pages\":64,\"unknown\":1"),
            s.replace("\"pool_pages\":64","\"pool_pages\":64.0"),
            s.chars().take(512).collect(),
            "[]".to_owned(),
            "x".repeat(65536),
        ] {assert!(parse_r6_kvstat(worker(),info(),&format!("KV {bad}")).is_err());}
    }
    #[test]fn inconsistent_native_geometry_and_unsupported_slots_fail_closed(){
        for (field,value) in [
            ("paged",Value::Bool(false)),("pool_pages",Value::from(65)),("nslots",Value::from(16)),
            ("free_tokens",Value::from(7)),("reserved_pages",Value::from(0)),("shared_pages",Value::from(100)),
            ("page_tokens",Value::from(128)),("slot_ctx",Value::from(2048)),("kv_type",Value::from("unknown")),
        ]{
            let mut v:Value=serde_json::from_str(&native()).unwrap();v[field]=value;
            assert!(parse_r6_kvstat(worker(),info(),&format!("KV {}",v)).is_err());
        }
        let mut v:Value=serde_json::from_str(&native()).unwrap();v["slots"][1]["slot"]=Value::from(0);
        assert!(parse_r6_kvstat(worker(),info(),&format!("KV {}",v)).is_err());
        let wrong=InfoReceipt{pool_tokens:32768,..info()};
        assert!(parse_r6_kvstat(worker(),wrong,&format!("KV {}",native())).is_err());
        assert!(parse_kvstat_with_slot_limit(worker(),info(),&format!("KV {}",native()),17).is_err());
    }
}

/// Exact experimental native CAPACITY V1 POSTLOAD receipt. Do not use it
/// as startup peak demand or infer normal backend acceptance. OS PCI/LUID and
/// owned-process WDDM observations must still be separately matched.
#[derive(Debug,Clone)]
pub struct NativePostloadCapacity{
    pub device:crate::capacity_admission::DeviceId,
    pub ordinal:u32,pub runtime_version:u32,pub driver_version:u32,
    pub allocator:crate::capacity_admission::DeviceFree,
    pub dxgi:crate::capacity_admission::DxgiBudget,
}
pub fn parse_native_postload(worker:WorkerKey,line:&str)->Result<NativePostloadCapacity,Fault>{
    use crate::capacity_admission::{DeviceId,DeviceFree,DxgiBudget};
    if line.len()>384||line.contains('\r')||line.contains('\n')||!line.is_ascii(){return Err(Fault::WrongDevice);}
    let v:Vec<_>=line.split_whitespace().collect();
    if v.len()!=16||v[0]!="CAPACITY"||v[1]!="V1"||v[2]!="POSTLOAD"{return Err(Fault::Missing);}
    let num=|i:usize|v[i].parse::<u64>().map_err(|_|Fault::WrongDevice);
    let pid=u32::try_from(num(3)?).map_err(|_|Fault::WrongWorker)?;
    if pid==0||pid!=worker.pid||worker.epoch==0||worker.launch_nonce==[0;16]{return Err(Fault::WrongWorker);}
    let ordinal=u32::try_from(num(4)?).map_err(|_|Fault::WrongDevice)?;
    if ordinal>=32 || v[5].len()!=16 || !v[5].bytes().all(|x|x.is_ascii_hexdigit()){return Err(Fault::WrongDevice);}
    let mut luid=[0u8;8];
    for (i,b) in luid.iter_mut().enumerate(){*b=u8::from_str_radix(&v[5][i*2..i*2+2],16).map_err(|_|Fault::WrongDevice)?;}
    let h=|i:usize,sz:usize|{
        if v[i].len()!=sz||!v[i].bytes().all(|x|x.is_ascii_hexdigit()){return Err(Fault::WrongDevice);}
        u32::from_str_radix(v[i],16).map_err(|_|Fault::WrongDevice)
    };
    let vendor=h(6,4)?;let device=h(7,4)?;let subsystem=h(8,8)?;
    if luid==[0;8]||vendor!=0x1002||device==0||subsystem==0||v[9]!="gfx1151"{return Err(Fault::WrongDevice);}
    let runtime_version=u32::try_from(num(10)?).map_err(|_|Fault::WrongDevice)?;
    let driver_version=u32::try_from(num(11)?).map_err(|_|Fault::WrongDevice)?;
    let(free,total,budget,usage)=(num(12)?,num(13)?,num(14)?,num(15)?);
    if runtime_version==0||driver_version==0||total==0||free>total||budget==0{return Err(Fault::WrongDevice);}
    let device=DeviceId{vendor:vendor as u16,device:device as u16,subsystem,luid,
        architecture:v[9].to_owned(),uuid:None};
    Ok(NativePostloadCapacity{
        ordinal,runtime_version,driver_version,
        allocator:DeviceFree{worker,device:device.clone(),free_bytes:free,total_bytes:total},
        dxgi:DxgiBudget{worker,luid,budget_bytes:budget,current_usage_bytes:usage},device
    })
}
#[cfg(test)]
mod native_postload_tests{
    use super::*;
    fn worker()->WorkerKey{WorkerKey{epoch:1,pid:2345,launch_nonce:[7;16]}}
    #[test]fn exact_native_cpu_wire_and_negative_cases(){
        let s=include_str!("../../../../qa/v6/capacity/native_capacity_wire.txt").trim_end();
        let r=parse_native_postload(worker(),s).unwrap();
        assert_eq!(r.device.luid,[8,6,1,0,0,0,0,0]);
        assert_eq!(r.allocator.free_bytes,100<<30);
        assert_eq!(r.dxgi.budget_bytes,104<<30);
        for bad in [s.replace(" 2345 "," 1234 "),s.replace("0806010000000000","0000000000000000"),
            s.replace("gfx1151","gfx1100"),s.replace("107374182400","118111600641"),
            s.replace("111669149696","0"),s.replace("POSTLOAD","PRELOAD"),
            "CAPACITY OFF".into(),format!("{s} garbage")]{
            assert!(parse_native_postload(worker(),&bad).is_err(),"{bad}");
        }
    }
}

/// Join three independently read local scopes. Native CAPACITY must have
/// arrived over verified owned socket; OS adapter enumeration/PDH are not
/// substitutes for runtime capacity. Only pure AMD is implemented here.
pub fn bind_pure_amd(
    r:NativePostloadCapacity,native_at:std::time::Instant,
    dxgi_rows:&[crate::capacity_dxgi::DxgiPhysicalRow],dxgi_at:std::time::Instant,
    wddm_rows:&[(String,Option<u64>)],wddm_at:std::time::Instant,
)->Result<crate::capacity_admission::DeviceObservation,Fault>{
    use crate::capacity_admission::{Timed,EvidenceSource,DeviceObservation};
    let key=r.allocator.worker;let luid=r.device.luid;
    let os=crate::capacity_dxgi::match_amd_native(dxgi_rows,&r.device)?;
    let process=crate::capacity_wddm::owned_positive_luids(key,wddm_rows)?;
    // Other positive LUID in this supposed pure AMD owned process is not
    // assumed harmless, and must not be treated as an unrelated external GPU.
    if process.len()!=1||!process.contains_key(&luid){return Err(Fault::WrongDevice);}
    if r.dxgi.worker!=key||r.dxgi.luid!=luid{return Err(Fault::WrongWorker);}
    Ok(DeviceObservation{
        runtime:Timed{value:r.allocator,at:native_at,source:EvidenceSource::OwnedNativeAllocator},
        owned_dxgi_budget:Some(Timed{value:r.dxgi,at:native_at,source:EvidenceSource::OwnedDxgiBudget}),
        os_identity:Timed{value:os,at:dxgi_at,source:EvidenceSource::OsVisibleDxgi},
        wddm_owned_pid:Some(Timed{value:(key,luid),at:wddm_at,source:EvidenceSource::OsVisibleDxgi})
    })
}

#[cfg(test)]
mod binding_tests{
    use super::*;
    use crate::capacity_dxgi::DxgiPhysicalRow;
    #[test]fn exact_three_source_binding_not_other_pid_or_duplicate_amd_alias(){
        let key=WorkerKey{epoch:1,pid:2345,launch_nonce:[7;16]};
        let r=parse_native_postload(key,include_str!("../../../../qa/v6/capacity/native_capacity_wire.txt").trim_end()).unwrap();
        let now=std::time::Instant::now();
        let row=DxgiPhysicalRow{name:"AMD Radeon 8060S".into(),vendor:r.device.vendor,device:r.device.device,
            subsystem:r.device.subsystem,luid:r.device.luid,software:false,reported_dedicated:1<<30,reported_shared:128<<30};
        let memory="pid_2345_luid_0x00000000_0x00010608_phys_0".to_owned();
        let foreign="pid_123_luid_0x00000000_0x0d75ebea_phys_0".to_owned();
        let another_owned="pid_2345_luid_0x00000000_0x0d75ebea_phys_0".to_owned();
        let mut alias=row.clone();alias.luid=[2;8];
        assert!(bind_pure_amd(r.clone(),now,&[row.clone(),alias],now,&[(memory.clone(),Some(1)),(foreign,Some(8))],now).is_ok());
        assert!(bind_pure_amd(r.clone(),now,&[row.clone(),row.clone()],now,&[(memory.clone(),Some(1))],now).is_err());
        assert!(bind_pure_amd(r.clone(),now,&[row.clone()],now,&[(another_owned.clone(),Some(1))],now).is_err());
        assert!(bind_pure_amd(r,now,&[row],now,&[(memory,Some(1)),(another_owned,Some(1))],now).is_err());
    }
}
