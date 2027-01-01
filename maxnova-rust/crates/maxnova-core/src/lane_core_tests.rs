//! Real loopback transport and owned OS child; no model, GPU, driver, or user process.
use super::*;
use std::io::{BufRead,BufReader,Write};
use std::net::{TcpListener,TcpStream};
use std::process::{Command,Stdio};
use std::fs;
use crate::job::spawn_owned;

fn serve(mut sock: TcpStream) -> std::io::Result<()> {
    let mut reader=BufReader::new(sock.try_clone()?);
    let mut line=String::new(); reader.read_line(&mut line)?;
    if line.trim()=="PING" {return sock.write_all(b"PONG\n");}
    if line.trim()=="INFO" {return sock.write_all(b"I 1 0 4096 8 0 0 0 0 0 2 4096 1 1 32768 1\n");}
    if line.trim()=="INFO META" {return sock.write_all(b"I META {}\n");}
    if line.trim()=="MEM" {return sock.write_all(b"M 1 90 110 20 10 30 120 5 100 95 0 0\n");}
    let f:Vec<_>=line.split_ascii_whitespace().collect();
    if f.first()!=Some(&"GEN") {return Ok(());}
    let rid=f[1]; let idx=5+f[3].parse::<usize>().unwrap();
    let marker=f[idx].parse::<i32>().unwrap(); let delay=f[idx+1].parse::<u64>().unwrap();
    writeln!(sock,"C {rid} 2 0")?;sock.flush()?;
    reader.get_ref().set_read_timeout(Some(Duration::from_millis(25)))?;
    let start=Instant::now();
    while start.elapsed()<Duration::from_millis(delay) {
        let mut control=String::new();
        match reader.read_line(&mut control){
            Ok(0)=>return Ok(()),
            Ok(_) if control.trim()==format!("X {rid}") => {writeln!(sock,"D {rid} cancel 2 0 1 0")?;return Ok(());}
            Ok(_) => (),
            Err(e) if matches!(e.kind(),std::io::ErrorKind::TimedOut|std::io::ErrorKind::WouldBlock)=>(),
            Err(e)=>return Err(e),
        }
    }
    writeln!(sock,"T {rid} {marker} 0.0\nD {rid} length 2 1 {delay} 1 0 0 0 0 0")?;
    sock.flush()
}

#[test]
#[ignore="owned helper process for CPU-only tests, not a standalone assertion"]
fn owned_socket_helper(){
    let Some(path)=std::env::var_os("MAXNOVA_TEST_OWNED_SOCKET") else{return};
    let fixed=std::env::var("MAXNOVA_FIXTURE_PORT").ok().and_then(|p|p.parse::<u16>().ok()).unwrap_or(0);
    let l=TcpListener::bind(("127.0.0.1",fixed)).unwrap();
    // Announce only after bind; never share or connect to a user's existing port.
    let out=PathBuf::from(path);
    let mut f=fs::OpenOptions::new().write(true).create_new(true).open(out).unwrap();
    writeln!(f,"{}",l.local_addr().unwrap().port()).unwrap();drop(f);
    #[cfg(windows)] if let Some(file)=std::env::var_os("MAXNOVA_TEST_DESC_FILE") {
        // This child inherits the private Windows job. Never request breakaway.
        drop(Command::new(std::env::current_exe().unwrap()).args(["--exact","engine_mgr::cpu_tests::owned_socket_helper","--ignored","--nocapture"])
            .env_remove("MAXNOVA_TEST_DESC_FILE").env_remove("MAXNOVA_FIXTURE_PORT").env("MAXNOVA_TEST_OWNED_SOCKET",file)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap());
    }
    l.set_nonblocking(true).unwrap();
    let ttl=Instant::now()+Duration::from_secs(120);
    while Instant::now()<ttl {
        match l.accept(){Ok((stream,_))=>{stream.set_nonblocking(false).unwrap();std::thread::spawn(move||{let _=serve(stream);});}
            Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>std::thread::sleep(Duration::from_millis(5)), Err(_)=>break}
    }
}

fn fixture() -> (EngineManager,PathBuf) {
    let dir=std::env::temp_dir().join(format!("maxnova-test-{}",uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();
    let portfile=dir.join("listen");
    let mut cmd=Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact","engine_mgr::cpu_tests::owned_socket_helper","--ignored","--nocapture"])
        .env("MAXNOVA_TEST_OWNED_SOCKET",&portfile).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let (mut child,job)=spawn_owned(&mut cmd).unwrap();
    let t=Instant::now();
    let port=loop{
        if let Some(p)=fs::read_to_string(&portfile).ok().and_then(|v|v.trim().parse::<u16>().ok()) {break p;}
        if t.elapsed()>Duration::from_secs(5) {let _=child.kill();let _=child.wait();panic!("isolated substitute failed to bind");}
        std::thread::sleep(Duration::from_millis(10));
    };
    let w=crate::worker_igpu::cpu_fixture(port,child,job,&dir);
    assert!(w.ping(Duration::from_secs(1)));
    let m=EngineManager::new_at(dir.clone(),18098,Some(dir.join("profile.json")));m.inner.scheduler.set_max_concurrency(4);
    let mut p=m.active_profile();p.model_path=w.model.to_string_lossy().into_owned();p.mode="igpu".into();p.igpu_max_ctx=w.max_ctx;
    {let mut r=m.inner.runtime.lock();r.epoch=1;r.worker=Some(Arc::new(ActiveWorker::Fusion(w)));r.profile=Some(p);r.phase="Ready";}
    *m.inner.active_mode.lock()="igpu".into();(m,dir)
}
fn request(id:&str, tok:i32,ms:i32)->GenRequest{
    GenRequest{request_id:Some(id.to_owned()),prompt_ids:vec![tok,ms],max_tokens:1,..Default::default()}
}
#[tokio::test(flavor="multi_thread",worker_threads=4)]
async fn long_prefill_60s_concurrency_scoped_cancel_and_status() {
    let(m,dir)=fixture(); let clock=Instant::now();
    let mut slow=m.generate_stream(request("A",101,60000)); let mut cancelled=m.generate_stream(request("B",202,60000));
    let mut eight=m.generate_stream(request("C",303,8000)); let mut quick=m.generate_stream(request("D",404,75));
    for r in [&mut slow,&mut cancelled,&mut eight,&mut quick] {assert!(matches!(r.recv().await,Some(GenEvent::Prefill{..})));}
    assert_eq!(m.inner.scheduler.status().active_count,4);
    let mut dup=m.generate_stream(request("B",909,0));assert!(matches!(dup.recv().await,Some(GenEvent::Error{..})));
    assert!(!m.cancel_active());assert!(m.cancel_request("B"));assert!(!m.cancel_request("missing"));
    let no_overwrite=m.load_model("missing-substitute.gguf",Some("igpu")).await;assert!(no_overwrite.is_err());
    assert_eq!(m.engine_generation(),1);assert!(m.is_running());
    assert!(matches!(quick.recv().await,Some(GenEvent::TokenId{token_id:404,..})));assert!(matches!(quick.recv().await,Some(GenEvent::Done{..})));
    let stimer=Instant::now(); let mut count=0;let mut times=vec![];
    while stimer.elapsed()<Duration::from_secs(8) {
        let t=Instant::now();let x=m.build_status_json();times.push(t.elapsed().as_micros());count+=1;
        assert_eq!(x["lifecycle"],"Generating");assert_eq!(x["running_ctx"],8192);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(matches!(cancelled.recv().await,Some(GenEvent::Error{..})));
    assert!(matches!(eight.recv().await,Some(GenEvent::TokenId{token_id:303,..})));assert!(matches!(eight.recv().await,Some(GenEvent::Done{..})));
    while clock.elapsed()<Duration::from_millis(59300){
        let t=Instant::now();let s=m.build_status_json();times.push(t.elapsed().as_micros());count+=1;
        assert_eq!(s["scheduler"]["active_count"],1);assert_eq!(s["active_request"]["request_id"],"A");assert_eq!(s["lifecycle"],"Generating");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(matches!(tokio::time::timeout(Duration::from_secs(5),slow.recv()).await.unwrap(),Some(GenEvent::TokenId{token_id:101,..})));
    assert!(matches!(slow.recv().await,Some(GenEvent::Done{..})));
    times.sort_unstable();let p95=times[times.len()*95/100];
    println!("CPU real child/loopback concurrent=4 successful=3 scoped_cancelled=1 8s+60s status_samples={count} p95_us={p95} max_us={} elapsed_ms={}",times.last().unwrap(),clock.elapsed().as_millis());
    assert!(p95<500000);assert_eq!(m.inner.history.lock().len(),3);
    let endpoint=match m.worker().unwrap().as_ref(){ActiveWorker::Fusion(f)=>f.port,_=>unreachable!()};
    m.stop_service().await;assert!(!m.is_running());assert!(TcpStream::connect(("127.0.0.1",endpoint)).is_err());
    fs::remove_dir_all(dir).unwrap()
}
#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn disconnect_stop_epoch_and_private_process_isolation(){
    let(m,d)=fixture();let (sibling,d2)=fixture();
    let mut r=m.generate_stream(request("disconnected",11,60000));assert!(matches!(r.recv().await,Some(GenEvent::Prefill{..})));drop(r);
    tokio::time::timeout(Duration::from_secs(7),async{while !m.inner.requests.lock().is_empty(){tokio::time::sleep(Duration::from_millis(20)).await;}}).await.unwrap();
    let old=m.engine_generation();let mut r=m.generate_stream(request("stopped",12,60000));assert!(matches!(r.recv().await,Some(GenEvent::Prefill{..})));
    tokio::time::timeout(Duration::from_secs(5),m.stop_service()).await.unwrap();assert!(m.engine_generation()>old);
    assert!(matches!(r.recv().await,Some(GenEvent::Error{..})));assert!(m.inner.history.lock().is_empty());
    let mut stale=m.generate_stream_on(request("retired",123,0),old);assert!(matches!(stale.recv().await,Some(GenEvent::Error{..})));
    assert!(sibling.is_running());let mut r=sibling.generate_stream(request("sibling",73,10));assert!(matches!(r.recv().await,Some(GenEvent::Prefill{..})));
    assert!(matches!(r.recv().await,Some(GenEvent::TokenId{token_id:73,..})));sibling.stop_service().await;
    fs::remove_dir_all(d).unwrap();fs::remove_dir_all(d2).unwrap();
}

#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn no_control_or_prompt_leaves_if_port_belongs_to_another_instance(){
    let(m,dir)=fixture();let w=m.worker().unwrap();
    let decoy=TcpListener::bind(("127.0.0.1",0)).unwrap();let client=TcpStream::connect(decoy.local_addr().unwrap()).unwrap();
    let (server,_)=decoy.accept().unwrap();
    let pid=std::process::id();
    assert!(crate::job::peer_is_owned(&client,pid),"test harness owns exact established flow");
    let ActiveWorker::Fusion(f)=w.as_ref() else{unreachable!()};
    // Retain our original worker handle but intentionally point at the other listener.
    let port=decoy.local_addr().unwrap().port();
    let watch=std::thread::spawn(move||{
        let(mut denied,_)=decoy.accept().unwrap();denied.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut byte=[0;1];use std::io::Read;denied.read(&mut byte).unwrap()
    });
    assert!(f.owned_socket_for_denial_test(port).is_err());
    assert_eq!(watch.join().unwrap(),0,"no handshake or prompt should be transmitted");
    server.set_read_timeout(Some(Duration::from_millis(100))).unwrap();drop(server);
    m.stop_service().await;fs::remove_dir_all(dir).unwrap();
}

#[test]
fn saved_config_rejects_invalid_type_and_failed_disk_write_without_changing_runtime(){
    let dir=std::env::temp_dir().join(format!("maxnova-config-{}",uuid::Uuid::new_v4()));fs::create_dir(&dir).unwrap();
    let file=dir.join("profile.json");let m=EngineManager::new_at(dir.clone(),18098,Some(file.clone()));
    let initial=m.get_config_json()["config"].clone();
    assert!(m.update_config_json(&json!({"igpu_max_ctx":1u64<<40})).is_err());
    assert!(m.update_config_json(&json!({"unknown_setting_123":true})).is_err());
    assert_eq!(m.get_config_json()["config"],initial);
    // Target a directory to force a real failed atomic replacement, without touching a user profile.
    if file.exists(){fs::remove_file(&file).unwrap();} fs::create_dir(&file).unwrap();
    assert!(m.update_config_json(&json!({"max_concurrency":8})).is_err());
    assert_eq!(m.get_config_json()["config"],initial);
    fs::remove_dir(&file).unwrap();
    let saved=m.update_config_json(&json!({"max_concurrency":8,"egpu_mode_override":"mall2","dual_gguf":"dual"})).unwrap();
    assert_eq!(saved["saved"],true);assert_eq!(saved["config"]["max_concurrency"],8);
    let fresh=EngineManager::new_at(dir.clone(),18099,Some(file));
    assert_eq!(fresh.active_profile().egpu_mode_override,"mall2");assert_eq!(fresh.active_profile().dual_gguf,"dual");
    assert!(fresh.build_status_json()["parallel_slots"].is_null());
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os="linux")]
fn tiny_header()->Vec<u8>{
    fn s(o:&mut Vec<u8>,s:&str){o.extend((s.len() as u64).to_le_bytes());o.extend(s.as_bytes());}
    let mut o=b"GGUF".to_vec();o.extend(3u32.to_le_bytes());o.extend(0u64.to_le_bytes());o.extend(4u64.to_le_bytes());
    s(&mut o,"general.architecture");o.extend(8u32.to_le_bytes());s(&mut o,"qwen4exp");
    for (k,v) in [("block_count",40u32),("embedding_length",2048),("context_length",8192)]{
        s(&mut o,&format!("qwen4exp.{k}"));o.extend(4u32.to_le_bytes());o.extend(v.to_le_bytes());}
    o
}
// A real existing CPU-owned worker remains alive when the independently
// validated target model/manifest binding is missing. No candidate native
// program starts, no training weights or user files exist in this fixture.
#[cfg(target_os="linux")]
#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn sidecar_preflight_rejects_unbound_target_before_retiring_current_worker(){
    let (m,dir)=fixture();m.inner.fixture_verify_sidecars.store(true,Ordering::Release);
    let exe=m.inner.fixture_exe.as_ref().unwrap();fs::create_dir_all(exe.parent().unwrap()).unwrap();fs::write(exe,b"NEVER EXECUTE sidecar preflight sentinel").unwrap();
    let model=dir.join("unbound.gguf");fs::write(&model,tiny_header()).unwrap();
    // Unrelated same-directory names must not substitute for the missing exact manifest.
    let alien=dir.join("engram-other.gguf");fs::write(&alien,b"unrelated sidecar sentinel").unwrap();
    let gen=m.engine_generation();assert!(m.is_running());
    let e=m.start_service(Some("igpu".into()),Some(model.to_string_lossy().into_owned())).await.unwrap_err();assert!(format!("{e:#}").contains("model sidecar binding preflight failed"),"{e:#}");
    assert_eq!(m.engine_generation(),gen);assert!(m.is_running());assert_eq!(m.build_status_json()["lifecycle"],"Ready");
    assert_eq!(fs::read(&alien).unwrap(),b"unrelated sidecar sentinel");assert_eq!(fs::read(exe).unwrap(),b"NEVER EXECUTE sidecar preflight sentinel");
    let mut r=m.generate_stream(request("still-owned",123,20));assert!(matches!(r.recv().await,Some(GenEvent::Prefill{..})));
    let mut done=false;while let Some(event)=r.recv().await{if matches!(event,GenEvent::Done{..}){done=true;}}assert!(done);
    m.try_stop_service().await.unwrap();fs::remove_dir_all(dir).unwrap();
}
#[cfg(target_os="linux")]
#[test]
fn sidecar_owned_worker_rejects_native_claim_of_unbound_mtp_and_exits(){
    use std::os::unix::fs::PermissionsExt;
    let dir=std::env::temp_dir().join(format!("maxnova-sidecar-false-ready-{}",uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();let model=crate::model_sidecars::fixture_external_ple(&dir).unwrap();
    let exe=dir.join("cpu-worker.sh");let helper=std::env::current_exe().unwrap().to_string_lossy().replace('\'',"'\"'\"'");
    // This existing CPU helper honestly substitutes an incorrect INFO (MTP
    // flag true) on a model whose verified catalogue contains no MTP.
    fs::write(&exe,format!("#!/bin/sh\nexport MAXNOVA_FIXTURE_PORT=\"$6\"\nexport MAXNOVA_TEST_OWNED_SOCKET=\"$PWD/port.$$\"\nexec '{helper}' --exact engine_mgr::cpu_tests::owned_socket_helper --ignored --nocapture\n")).unwrap();
    fs::set_permissions(&exe,fs::Permissions::from_mode(0o700)).unwrap();
    let policy=crate::worker_igpu::fusion_sidecar_policy("off",false,false,false);
    let binding=Arc::new(crate::model_sidecars::verify(&model,None,policy,None).unwrap());assert!(!binding.embedded_mtp&&binding.mtp_path().is_none());
    let mut w=MaxNovaFusionWorker::new(FusionWorkerConfig{exe:exe.clone(),model,repo_root:dir.clone(),scan_dirs:vec![],max_ctx:4096,chunk:512,preferred_port:8730,v5_mode:"auto".into(),draft_mode:"off".into(),draft_controls:FusionDraftControls{spec_decode:false,prompt_lookup:false,draft_graph:false},parallel_slots:1,kv_paged:true,kvsnap_enabled:false,kvsnap_quota_mib:0,kvsnap_dir:String::new(),cvec_path:String::new(),cvec_mode:"project".into(),cvec_scale:1.,cvec_layers:String::new()});
    w.attach_verified_sidecars(binding.clone()).unwrap();
    let err=w.start_cpu_fixture(&exe,Duration::from_secs(10),None).unwrap_err();assert!(err.to_string().contains("native reports MTP without a verified"),"{err:#}");
    assert!(!w.alive());assert!(w.model_sidecar_lease().is_none());assert!(TcpStream::connect(("127.0.0.1",w.port)).is_err());assert!(!crate::worker_igpu::model_cleanup_unverified());
    w.stop_checked().unwrap();drop(w);drop(binding);fs::remove_dir_all(dir).unwrap();
}
#[cfg(target_os="linux")]
#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn launch_reads_back_real_info_and_restores_prior_model_if_target_loader_exits(){
    use std::os::unix::fs::PermissionsExt;
    let dir=std::env::temp_dir().join(format!("maxnova-rollback-{}",uuid::Uuid::new_v4()));let bin=dir.join("mte-hip-engine");fs::create_dir_all(&bin).unwrap();
    let stable=dir.join("alpha.gguf");let broken=dir.join("bad.gguf");
    fs::write(&stable,tiny_header()).unwrap();fs::write(&broken,tiny_header()).unwrap();
    let exe=bin.join("maxnova-igpu-engine.exe");
    let helper=std::env::current_exe().unwrap().to_string_lossy().replace('\'',"'\"'\"'");
    fs::write(&exe,format!("#!/bin/sh\ncase \"$1\" in *bad.gguf) exit 23;; esac\nexport MAXNOVA_FIXTURE_PORT=\"$6\"\nexport MAXNOVA_TEST_OWNED_SOCKET=\"$PWD/port.$$\"\nexec '{helper}' --exact engine_mgr::cpu_tests::owned_socket_helper --ignored --nocapture\n")).unwrap();
    fs::set_permissions(&exe,fs::Permissions::from_mode(0o700)).unwrap();
    let m=EngineManager::new_at(dir.clone(),18199,Some(dir.join("profile.json")));
    m.update_config_json(&json!({"max_concurrency":8})).unwrap();
    m.load_model(stable.to_str().unwrap(),Some("igpu")).await.unwrap();
    let before=m.build_status_json();assert_eq!(before["parallel_slots"],2);assert_eq!(before["running_ctx"],4096);
    let generation=m.engine_generation();let (launch,model)=m.running_dispatch_snapshot(Some(generation)).unwrap();
    assert_eq!(model,stable.to_string_lossy());assert_eq!(launch.vision_res_tier,"std");
    m.update_config_json(&json!({"vision_res_tier":"low"})).unwrap();
    assert_eq!(m.runtime_config().vision_res_tier,"low");
    assert_eq!(m.running_dispatch_snapshot(Some(generation)).unwrap().0.vision_res_tier,"std");
    assert!(m.running_dispatch_snapshot(Some(generation+1)).is_none());
    m.update_config_json(&json!({"vision_res_tier":"std"})).unwrap();
    assert_eq!(before["capabilities"]["vision_supported"],false);
    assert_eq!(before["capabilities"]["concurrency_supported"],true);
    assert_eq!(before["capabilities"]["sampling_runtime_verified"],true);
    assert_eq!(before["model_declared_context"],8192);
    assert_eq!(before["memory_budget"]["status"],"unknown");
    assert!(before["memory_budget"]["required_bytes"].is_null());
    assert_eq!(before["memory_budget"]["native_info_receipt"]["pool_tokens"],32768);
    assert_eq!(before["memory_budget"]["ready_memory_receipt"]["committed_current_bytes"],120);
    assert_eq!(before["memory_budget"]["ready_memory_receipt"]["source"],"owned_worker_MEM_v1_ready");
    let e=m.load_model(broken.to_str().unwrap(),Some("igpu")).await.unwrap_err().to_string();
    assert!(e.contains("已重新启动原模型"),"{e}");let after=m.build_status_json();
    assert_eq!(after["lifecycle"],"Ready");assert_eq!(m.active_model_path(),stable.to_string_lossy());
    assert!(m.engine_generation()>before["engine_generation"].as_u64().unwrap());
    assert_eq!(m.active_profile().model_path,stable.to_string_lossy());
    m.stop_service().await;
    let stopped=m.build_status_json();assert!(stopped["memory_budget"]["ready_memory_receipt"].is_null());
    assert!(m.running_dispatch_snapshot(Some(generation)).is_none());
    assert!(stopped["memory_budget"]["native_info_receipt"].is_null());assert!(stopped["model_declared_context"].is_null());
    assert_eq!(stopped["capabilities"]["concurrency_supported"],false);
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os="linux")]
#[test]
fn basalt_blocked_ready_and_cancelled_untagged_stdio_are_bounded_and_isolated(){
    use std::os::unix::fs::PermissionsExt;
    let d=std::env::temp_dir().join(format!("basalt-owned-{}",uuid::Uuid::new_v4()));fs::create_dir_all(&d).unwrap();
    let exe=d.join("basalt-cpu.sh");
    fs::write(&exe, r#"#!/bin/sh
case "$2" in *hang*) while IFS= read -r unused; do :; done; exit 0;; esac
printf 'READY\n'
while IFS= read -r line;do
  case "$line" in
    'GEN '*' 202') printf 'T 202\nDONE finish=stop gen_n=1\n';;
    'GEN '*) printf 'PP 0 1\n';;
    'STOP') printf 'T 999\nDONE finish=cancel gen_n=1\n';;
    'QUIT') exit 0;;
  esac
done
"#).unwrap();fs::set_permissions(&exe,fs::Permissions::from_mode(0o700)).unwrap();
    let build=|name:&str|{
        let model=d.join(name);fs::write(&model,[0u8;192]).unwrap();
        let mut w=BasaltServeWorker::new(BasaltWorkerConfig{exe:exe.clone(),model,repo_root:d.clone(),profile_path:None,kernel_tag:"v16_twin".into(),max_ctx:8192,kv_format:"nvfp4".into(),kv_resident:256,vram_reserve_mib:1024,ram_reserve_mib:1024,conv_cache_mib:0,conv_cache_disk_mib:0,conv_cache_dir:d.clone(),spec_decode:false,spec_win:1,suffix_draft:0,prefill_limit:2048,prefill_cpu_share:0.5,prefill_max_rows:64,adapt_swaps:0,pool_workers:1,prompt_cache:0,lent_experts:0,cpu_tiny_max:0,mode_override:"auto".into(),max_concurrency:1});
        w.device_uuid=Some("GPU-00000000-0000-0000-0000-000000000001".into()); w
    };
    let mut hang=build("hang.basalt");let t=Instant::now();assert!(hang.start_cpu_fixture(&d,Duration::from_millis(150)).is_err());assert!(!hang.alive());assert!(t.elapsed()<Duration::from_secs(4));
    let mut w=build("normal.basalt");
    let args=w.build_args();let ix=args.iter().position(|s|s=="--vram-reserve-mib").unwrap();assert_eq!(args[ix+1],"1536");
    assert_eq!(w.build_env().into_iter().find(|(k,_)|k=="CUDA_VISIBLE_DEVICES").unwrap().1,w.device_uuid.clone().unwrap());
    w.cfg.kv_format="k8v4".into();assert!(w.start_cpu_fixture(&d,Duration::from_secs(1)).is_err());assert!(!w.alive());
    w.cfg.kv_format="nvfp4".into();w.start_cpu_fixture(&d,Duration::from_secs(1)).unwrap();
    let cancelled=AtomicBool::new(false);let mut output=vec![];
    w.generate_ids_blocking(&[101],1,&Default::default(),Some(&cancelled),|e|{match e{BasaltStreamEvent::Prefill{..}=>cancelled.store(true,Ordering::Release),BasaltStreamEvent::TokenId(t)=>output.push(t),_=>{}};true}).unwrap();
    assert!(output.is_empty(),"late token from cancelled request must not escape");
    // A legacy untagged child cannot prove ownership of later replies. Its
    // real QUIT/EOF/natural exit must be confirmed; never reuse the same lane.
    assert!(!w.alive());
    assert!(w.generate_ids_blocking(&[202],1,&Default::default(),None,|e|{if let BasaltStreamEvent::TokenId(t)=e{output.push(t);} true}).is_err());
    assert!(output.is_empty());
    let mut next=build("next.basalt");
    next.start_cpu_fixture(&d,Duration::from_secs(1)).unwrap();
    next.generate_ids_blocking(&[202],1,&Default::default(),None,|e|{if let BasaltStreamEvent::TokenId(t)=e{output.push(t);} true}).unwrap();
    assert_eq!(output,[202]);next.stop_checked().unwrap();assert!(!next.alive());fs::remove_dir_all(d).unwrap();
}

#[cfg(windows)]
#[test]
fn closing_private_job_terminates_owned_descendant_without_stopping_other_job(){
    let dir=std::env::temp_dir().join(format!("maxnova-job-{}",uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();
    let start=|key:&str,desc:bool|{
        let mut c=Command::new(std::env::current_exe().unwrap());c.args(["--exact","engine_mgr::cpu_tests::owned_socket_helper","--ignored","--nocapture"])
            .env("MAXNOVA_TEST_OWNED_SOCKET",dir.join(key)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        if desc{c.env("MAXNOVA_TEST_DESC_FILE",dir.join("desc"));}
        spawn_owned(&mut c).unwrap()
    };
    let(mut parent,job_a)=start("A",true);let(mut other,job_b)=start("B",false);
    let port=|name:&str|{let limit=Instant::now()+Duration::from_secs(8);loop{
        if let Some(p)=fs::read_to_string(dir.join(name)).ok().and_then(|s|s.trim().parse::<u16>().ok()){break p;}
        assert!(Instant::now()<limit,"substitute failed to become ready");std::thread::sleep(Duration::from_millis(20));}};
    let(a,b,desc)=(port("A"),port("B"),port("desc"));
    let connect=|n:u16|TcpStream::connect_timeout(&std::net::SocketAddr::from(([127,0,0,1],n)),Duration::from_millis(200)).is_ok();
    assert!(connect(a)&&connect(b)&&connect(desc));drop(job_a);let t=Instant::now();
    while parent.try_wait().unwrap().is_none()||connect(desc){assert!(t.elapsed()<Duration::from_secs(8));std::thread::sleep(Duration::from_millis(20));}
    assert!(!connect(a));assert!(other.try_wait().unwrap().is_none()&&connect(b));
    drop(job_b);let _=other.wait().unwrap();fs::remove_dir_all(dir).unwrap();
}

#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn concurrent_stops_wait_for_same_owned_cleanup_and_do_not_touch_other_generation(){
    let(m,dir)=fixture();let(mut a,mut b)=(m.generate_stream(request("a",101,60000)),m.generate_stream(request("b",202,60000)));
    assert!(matches!(a.recv().await,Some(GenEvent::Prefill{..})));assert!(matches!(b.recv().await,Some(GenEvent::Prefill{..})));
    let port=match m.worker().unwrap().as_ref(){ActiveWorker::Fusion(w)=>w.port,_=>unreachable!()};
    let(r,s)=tokio::join!(m.try_stop_service(),m.try_stop_service());assert!(r.is_ok()&&s.is_ok(),"{r:?}, {s:?}");
    assert!(TcpStream::connect(("127.0.0.1",port)).is_err());assert_eq!(m.build_status_json()["lifecycle"],"Stopped");
    // Inject a failed receipt into the isolated state, not a hardware failure.
    m.inner.runtime.lock().cleanup_error=Some("simulated OS cleanup readback error".to_owned());
    assert!(m.try_stop_service().await.is_err());
    fs::remove_dir_all(dir).unwrap();
}


// Whole EngineManager path, on the same owned TCP child substitute as the
// direct worker tests. Only its native BATCHINFO/terminal protocol is mocked;
// real async permit acquisition, request map and worker stop are exercised.
#[tokio::test(flavor="multi_thread",worker_threads=4)]
async fn continuous_manager_exact_worker_queue_and_generation_control(){
    let dir=std::env::temp_dir().join(format!("maxnova-manager-cont-{}",uuid::Uuid::new_v4()));
    fs::create_dir(&dir).unwrap();let file=dir.join("port");
    let mut cmd=Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact","worker_igpu::tests::continuous_owned_cpu_helper","--ignored","--nocapture"])
        .env("MAXNOVA_CONTINUOUS_CPU_LISTEN",&file).env("MAXNOVA_CONTINUOUS_CPU_OFFLOAD","1")
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let (mut child,job)=spawn_owned(&mut cmd).unwrap();let now=Instant::now();
    let port=loop{
        if let Some(p)=fs::read_to_string(&file).ok().and_then(|s|s.trim().parse::<u16>().ok()){break p;}
        if now.elapsed()>Duration::from_secs(5){let _=crate::job::stop_owned(Some(child),Some(job));panic!("fixture bind timeout");}
        assert!(child.try_wait().unwrap().is_none());tokio::time::sleep(Duration::from_millis(10)).await;
    };
    let mut w=crate::worker_igpu::cpu_fixture(port,child,job,&dir);
    crate::worker_igpu::verify_continuous_cpu_fixture(&mut w,true);
    let scheduler=w.continuous_batch_scheduler().unwrap();
    let m=EngineManager::new_at(dir.clone(),18199,Some(dir.join("profile.json")));
    let mut p=m.active_profile();p.model_path=w.model.to_string_lossy().into_owned();p.mode="igpu".into();p.igpu_max_ctx=w.max_ctx;
    {let mut r=m.inner.runtime.lock();r.epoch=21;r.worker=Some(Arc::new(ActiveWorker::Fusion(w)));r.profile=Some(p);r.phase="Ready";}
    *m.inner.active_mode.lock()="igpu".into();
    let req=|id:&str,marker:i32|GenRequest{request_id:Some(id.into()),prompt_ids:vec![marker,2],max_tokens:2,eos_ids:vec![9],..Default::default()};
    let mut ordinary=m.generate_stream(req("ordinary",1));assert!(matches!(ordinary.recv().await,Some(GenEvent::Error{..})));
    let mut stale=m.generate_private_continuous_stream(req("stale",1),20,0);assert!(matches!(stale.recv().await,Some(GenEvent::Error{..})));
    let mut streams=Vec::new();
    for n in 0..16{let id=format!("actual-{n}");streams.push((id.clone(),m.generate_private_continuous_stream(req(&id,n+1),21,0)));}
    for (_,r) in &mut streams{
        let a=tokio::time::timeout(Duration::from_secs(5),r.recv()).await.unwrap();
        assert!(matches!(a,Some(GenEvent::Prefill{..})),"unexpected {a:?}");
        assert!(matches!(r.recv().await,Some(GenEvent::TokenId{..})));
    }
    assert_eq!(scheduler.status().active_count,16);assert_eq!(m.inner.scheduler.status().active_count,0);
    assert!(m.pause_private_continuous_request(20,&streams[0].0,true).is_err());
    assert!(m.resume_private_continuous_request(20,&streams[0].0).is_err());
    let mut waiting=m.generate_private_continuous_stream(req("same-priority",77),21,0);
    tokio::time::timeout(Duration::from_secs(2),async{while scheduler.status().queued_count!=1{tokio::time::sleep(Duration::from_millis(3)).await;}}).await.unwrap();
    assert_eq!(scheduler.status().active_count,16);assert_eq!(m.inner.scheduler.status().active_count,0);
    let mut urgent=m.generate_private_continuous_stream(req("urgent",99),21,2);
    let mut victim=None;
    tokio::time::timeout(Duration::from_secs(4),async{
        loop{let st=m.build_status_json();
            if let Some(row)=st["requests"].as_array().unwrap().iter().find(|r|r["phase"]=="offloaded"){
                victim=Some(row["request_id"].as_str().unwrap().to_string());
                assert_eq!(st["scheduler"]["active_count"],17);assert_eq!(st["scheduler"]["native_resident_capacity"],16);
                assert_eq!(m.get_queue_status_json()["offloaded_requests"],1);break;
            }tokio::time::sleep(Duration::from_millis(3)).await;
        }
    }).await.unwrap();
    async fn drain(r:&mut mpsc::Receiver<GenEvent>)->bool{
        let mut complete=false;while let Some(e)=r.recv().await{if matches!(e,GenEvent::Done{..}){complete=true;}}complete
    }
    // Cancel ordinary waiter while urgent has the extra logical permit.
    assert!(m.cancel_request("same-priority"));
    assert!(!tokio::time::timeout(Duration::from_secs(5),drain(&mut waiting)).await.unwrap());
    assert!(tokio::time::timeout(Duration::from_secs(5),drain(&mut urgent)).await.unwrap());
    let i=streams.iter().position(|(id,_)|Some(id)==victim.as_ref()).unwrap();let(_,mut v)=streams.remove(i);
    assert!(tokio::time::timeout(Duration::from_secs(5),drain(&mut v)).await.unwrap());
    for(id,_)in &streams{assert!(m.cancel_private_continuous_request(20,id).is_err());assert!(m.cancel_private_continuous_request(21,id).is_ok());}
    for(_,mut r)in streams{assert!(!tokio::time::timeout(Duration::from_secs(5),drain(&mut r)).await.unwrap());}
    let st=scheduler.status();assert_eq!((st.active_count,st.queued_count,st.completed_total,st.cancelled_total,st.failed_total),(0,0,2,16,0));
    assert_eq!(m.inner.scheduler.status().active_count,0);
    let snapshot=m.private_continuous_status();let receipts=snapshot["recent_terminal_receipts"].as_array().unwrap();
    assert_eq!(receipts.iter().filter(|r|r["outcome"]=="completed"&&r["native_terminal_confirmed"]==true).count(),2);
    assert_eq!(receipts.iter().filter(|r|r["outcome"]=="cancelled"&&r["native_terminal_confirmed"]==true).count(),15);
    assert_eq!(receipts.iter().filter(|r|r["outcome"]=="no_native_dispatch"&&r["native_terminal_confirmed"]==false).count(),1);
    m.try_stop_service().await.unwrap();assert!(TcpStream::connect(("127.0.0.1",port)).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test(flavor="multi_thread",worker_threads=2)]
async fn observed_ttft_history_is_bound_to_actual_native_token_and_generation(){
    let(m,dir)=fixture();let generation=m.engine_generation();
    let mut response=m.generate_stream(request("ttft-owned",77,150));
    assert!(matches!(response.recv().await,Some(GenEvent::Prefill{..})));
    assert!(matches!(response.recv().await,Some(GenEvent::TokenId{token_id:77,..})));
    let Some(GenEvent::Done{timings,..})=response.recv().await else{panic!("missing actual terminal")};
    let first=timings.ttft_model_ms.expect("actual observed token");
    let worker=timings.ttft_worker_ms.unwrap();
    let queue=timings.queue_wait_ms.unwrap();
    assert!(first>=130.0&&worker>=130.0&&first>=worker);
    assert!((first-worker-queue).abs()<0.1);
    assert_eq!(timings.ttft_scope.as_deref(),Some("engine_manager_accept_to_owned_worker_raw_token"));
    assert_eq!(timings.ttft_first_delta_ms,None);
    let h=m.get_history_json();let row=&h["history"][0];
    assert_eq!(row["request_id"],"ttft-owned");assert_eq!(row["engine_generation"],generation);
    assert_eq!(row["ttft_model_ms"].as_f64(),Some(first));
    m.try_stop_service().await.unwrap();assert!(!m.is_running());
    drop(m);fs::remove_dir_all(dir).unwrap();
}
