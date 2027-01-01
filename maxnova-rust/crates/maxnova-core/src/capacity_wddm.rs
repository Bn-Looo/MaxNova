//! Optional native WDDM read-only observation. English PDH counter names
//! avoid localized Windows labels. No D3D/HIP device or GPU kernel created.
//! Caller must hold the actual Child/epoch and run in a bounded isolated
//! query helper; this synchronous native OS API has no hard internal timeout.
//! It is not enabled by default and cannot authorize a hardware test.
use std::collections::BTreeMap;
use crate::capacity_admission::{Fault,WorkerKey};

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct WddmInstance{pub pid:u32,pub luid:[u8;8],pub physical_index:u32}
fn hex_u32(s:&str)->Option<u32>{
    let h=s.strip_prefix("0x")?;
    if h.len()!=8||!h.bytes().all(|b|b.is_ascii_hexdigit()){return None;}
    u32::from_str_radix(h,16).ok()
}
/// `pid_N_luid_0xHIGH_0xLOW_phys_N`, exact OS GPU Process Memory instance.
/// The byte encoding is Windows LUID { LowPart, HighPart }, little endian.
pub fn parse_gpu_process_instance(s:&str)->Option<WddmInstance>{
    if s.len()>160||!s.is_ascii(){return None;}
    let s=s.to_ascii_lowercase();let mut f=s.split('_');
    if f.next()? !="pid"{return None;}
    let pid=f.next()?.parse::<u32>().ok()?;
    if pid==0||f.next()? !="luid"{return None;}
    let hi=hex_u32(f.next()?)?;let lo=hex_u32(f.next()?)?;
    if hi==0&&lo==0 || f.next()? !="phys"{return None;}
    let physical_index=f.next()?.parse::<u32>().ok()?;
    if f.next().is_some(){return None;}
    let mut luid=[0u8;8];luid[..4].copy_from_slice(&lo.to_le_bytes());luid[4..].copy_from_slice(&hi.to_le_bytes());
    Some(WddmInstance{pid,luid,physical_index})
}
/// An actual positive WDDM memory allocation for the exact owned PID. No
/// stale prior-PID value, no CUDA use assumption from total GPU utilization.
/// Duplicate same PID/LUID/physical rows fail closed. Other PIDs ignored.
pub fn owned_positive_luids(worker:WorkerKey,rows:&[(String,Option<u64>)])->Result<BTreeMap<[u8;8],u64>,Fault>{
    let mut by_phys=BTreeMap::new();let mut by_luid=BTreeMap::<[u8;8],u64>::new();
    let prefix=format!("pid_{}_",worker.pid);
    for (name,bytes) in rows{
        let n=name.to_ascii_lowercase();
        if !n.starts_with(&prefix){continue;}
        let id=parse_gpu_process_instance(name).ok_or(Fault::WrongDevice)?;
        if id.pid!=worker.pid{return Err(Fault::WrongWorker);}
        let b=bytes.ok_or(Fault::Missing)?;
        if by_phys.insert((id.luid,id.physical_index),b).is_some(){return Err(Fault::WrongDevice);}
        if b>0{
            let e=by_luid.entry(id.luid).or_default();
            *e=e.checked_add(b).ok_or(Fault::WrongDevice)?;
        }
    }
    if by_luid.is_empty(){return Err(Fault::Missing);}
    Ok(by_luid)
}
#[cfg(windows)]
pub fn query_process_committed()->Result<Vec<(String,Option<u64>)>,Fault>{
    use windows_sys::Win32::System::Performance::{
        PdhOpenQueryW,PdhCloseQuery,PdhAddEnglishCounterW,PdhCollectQueryData,
        PdhGetFormattedCounterArrayW,PDH_FMT_LARGE,PDH_MORE_DATA,PDH_FMT_COUNTERVALUE_ITEM_W,
    };
    struct Query(isize);
    impl Drop for Query{fn drop(&mut self){unsafe{PdhCloseQuery(self.0);}}}
    let path:Vec<u16>=r"\GPU Process Memory(*)\Total Committed".encode_utf16().chain(Some(0)).collect();
    let mut h=0isize;let mut c=0isize;
    unsafe{
        if PdhOpenQueryW(std::ptr::null(),0,&mut h)!=0||h==0{return Err(Fault::Missing);}
        let _q=Query(h);
        if PdhAddEnglishCounterW(h,path.as_ptr(),0,&mut c)!=0||c==0||
            PdhCollectQueryData(h)!=0{return Err(Fault::Missing);}
        let(mut bytes,mut n)=(0u32,0u32);
        if PdhGetFormattedCounterArrayW(c,PDH_FMT_LARGE,&mut bytes,&mut n,std::ptr::null_mut())!=PDH_MORE_DATA ||
            bytes==0||bytes>16*1024*1024{return Err(Fault::Missing);}
        // Aligned backing storage, bounded retry on a growing instance list.
        for _ in 0..2{
            let len=bytes as usize;
            let mut backing=vec![0usize;len.div_ceil(std::mem::size_of::<usize>())];
            let ptr=backing.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            let result=PdhGetFormattedCounterArrayW(c,PDH_FMT_LARGE,&mut bytes,&mut n,ptr);
            if result==PDH_MORE_DATA && bytes>0&&bytes<=16*1024*1024{continue;}
            if result!=0||bytes as usize>len||n>32768||
                (n as usize).checked_mul(std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>()).is_none_or(|v|v>len){
                return Err(Fault::Missing)
            }
            let start=backing.as_ptr() as usize;let end=start.checked_add(bytes as usize).ok_or(Fault::Missing)?;
            let items=std::slice::from_raw_parts(ptr,n as usize);
            let mut rows=Vec::with_capacity(n as usize);
            for it in items{
                let name_ptr=it.szName as usize;
                if name_ptr<start||name_ptr>=end||name_ptr%2!=0{return Err(Fault::Missing);}
                let remaining=((end-name_ptr)/2).min(256);
                if remaining==0{return Err(Fault::Missing);}
                let units=std::slice::from_raw_parts(it.szName,remaining);
                let z=units.iter().position(|x|*x==0).ok_or(Fault::Missing)?;
                let name=String::from_utf16(&units[..z]).map_err(|_|Fault::Missing)?;
                let value=if it.FmtValue.CStatus<=1{u64::try_from(it.FmtValue.Anonymous.largeValue).ok()}else{None};
                rows.push((name,value));
            }
            return Ok(rows)
        }
        Err(Fault::Missing)
    }
}
#[cfg(not(windows))]
pub fn query_process_committed()->Result<Vec<(String,Option<u64>)>,Fault>{Err(Fault::Missing)}

#[cfg(test)]
mod tests{
    use super::*;
    fn w()->WorkerKey{WorkerKey{epoch:7,pid:2345,launch_nonce:[9;16]}}
    #[test]fn exact_luid_pid_and_phys(){
        let s="pid_2345_luid_0x00000000_0x00010608_phys_0";
        let i=parse_gpu_process_instance(s).unwrap();assert_eq!(i.pid,2345);
        assert_eq!(i.luid,[8,6,1,0,0,0,0,0]);assert_eq!(i.physical_index,0);
        for bad in ["pid_0_luid_0x00000000_0x00010608_phys_0","pid_2345_luid_0x00000000_0x00000000_phys_0","pid_2345_luid_0x0_0x00010608_phys_0",
            "pid_2345_luid_0x00000000_0x00010608_phys_0#1","pid_2345_luid_0x00000000_0x00010608_phys_0_eng_1"]{assert!(parse_gpu_process_instance(bad).is_none());}
    }
    #[test]fn foreign_process_or_zero_or_invalid_not_owned_proof(){
        let owned="pid_2345_luid_0x00000000_0x00010608_phys_0".to_owned();
        let foreign="pid_23456_luid_0x00000000_0x00010608_phys_0".to_owned();
        assert_eq!(owned_positive_luids(w(),&[(foreign.clone(),Some(100))]),Err(Fault::Missing));
        assert_eq!(owned_positive_luids(w(),&[(owned.clone(),Some(0)),(foreign,Some(100))]),Err(Fault::Missing));
        assert_eq!(owned_positive_luids(w(),&[(owned.clone(),None)]),Err(Fault::Missing));
        assert_eq!(owned_positive_luids(w(),&[(owned.clone(),Some(1)),(owned.clone(),Some(2))]),Err(Fault::WrongDevice));
        assert_eq!(owned_positive_luids(w(),&[(owned,Some(1024))]).unwrap().values().copied().collect::<Vec<_>>(),vec![1024]);
    }
}
