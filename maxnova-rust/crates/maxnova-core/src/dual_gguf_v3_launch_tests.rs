use super::*;
const U:&str="GPU-a1234567-abcd-cdef-1234-0123456789ab";
fn h(v:&[u8])->String{hex::encode(Sha256::digest(v))}
fn write_json(p:&Path,v:&Value)->String{
    let data=serde_json::to_vec_pretty(v).unwrap();fs::write(p,&data).unwrap();h(&data)
}
fn read_json(p:&Path)->Value{serde_json::from_slice(&fs::read(p).unwrap()).unwrap()}
fn entry(root:&Path,name:&str)->FileEntry{let data=fs::read(root.join(name)).unwrap();FileEntry{path:name.into(),bytes:data.len()as u64,sha256:h(&data)}}
fn gguf()->Vec<u8>{
    fn string(out:&mut Vec<u8>,s:&str){out.extend((s.len()as u64).to_le_bytes());out.extend(s.as_bytes());}
    let mut out=b"GGUF".to_vec();out.extend(3u32.to_le_bytes());out.extend(0u64.to_le_bytes());out.extend(5u64.to_le_bytes());
    string(&mut out,"general.architecture");out.extend(8u32.to_le_bytes());string(&mut out,"qwen4exp");
    for (k,v) in [("block_count",40u32),("embedding_length",2048),("context_length",8192),("expert_count",256)]{
        string(&mut out,&format!("qwen4exp.{k}"));out.extend(4u32.to_le_bytes());out.extend(v.to_le_bytes());
    }
    out
}
fn fake_pe()->Vec<u8>{
    // Synthetic PE-shaped fixture ONLY: never loaded/executed, not a build
    // result. The actual CPU subprocess in a separate test is /bin/sh.
    let mut b=vec![0u8;512];b[..2].copy_from_slice(b"MZ");b[0x3c..0x40].copy_from_slice(&128u32.to_le_bytes());
    b[128..132].copy_from_slice(b"PE\0\0");b[132..134].copy_from_slice(&0x8664u16.to_le_bytes());
    b[148..150].copy_from_slice(&240u16.to_le_bytes());b[150..152].copy_from_slice(&0x22u16.to_le_bytes());b[152..154].copy_from_slice(&0x20bu16.to_le_bytes());
    b
}
struct Fixture{root:PathBuf,run:PathBuf,model:PathBuf,model_mf:PathBuf,model_sha:String,pins:Pins}
impl Drop for Fixture{fn drop(&mut self){let _=fs::remove_dir_all(&self.root);}}
impl Fixture {
    fn new()->Self{
        let root=std::env::temp_dir().join(format!("maxnova-wire3-plan-{}",uuid::Uuid::new_v4()));
        let run=root.join("runtime-wire3");fs::create_dir_all(&run).unwrap();
        fs::write(run.join(EXE_NAME),fake_pe()).unwrap();fs::write(run.join(DLL_NAME),b"synthetic CPU fixture companion").unwrap();
        fs::write(run.join("other.dll"),b"synthetic dependency").unwrap();
        let exe=entry(&run,EXE_NAME);let companion=entry(&run,DLL_NAME);let deps=vec![companion.clone(),entry(&run,"other.dll")];
        let dep_digest=deps_digest(&deps);let dep_bytes=deps.iter().map(|e|e.bytes).sum::<u64>();let prior=h(b"reviewed test-only old receipt");
        let dep_sha=write_json(&run.join(DEP_MANIFEST),&json!({"schema":"maxnova.ov59-wire3-companions/1","wire_version":3,"cuda_tail_abi":2,
            "prior_runtime_receipt_sha256":prior,"dependency_digest":dep_digest,"file_count":deps.len(),"total_bytes":dep_bytes,"companion":companion,"files":deps}));
        let compiler=h(b"fixture compiler");let patch=h(b"fixture patch");let main=h(b"fixture base");
        let mut source_entries=UNITS.iter().map(|u|FileEntry{path:format!("ov59-maxnova-final/{u}"),bytes:31,sha256:h(u.as_bytes())}).collect::<Vec<_>>();
        source_entries.push(FileEntry{path:"ov59-maxnova-final/v6_dual_wire_v3.hpp".into(),bytes:41,sha256:h(b"fixture header")});
        let source_bytes=source_entries.iter().map(|e|e.bytes).sum::<u64>();
        let source_sha=write_json(&run.join(SOURCE_MANIFEST),&json!({"schema":"maxnova.ov59-wire3-source/1","wire_version":3,"cuda_tail_abi":2,
            "arch":"gfx1151","windows_sdk":"10.0.26100.0","hipcc_sha256":compiler,"native_patch_sha256":patch,"base_v6_main_sha256":main,
            "units":UNITS,"source_file_count":source_entries.len(),"source_bytes":source_bytes,"gpu_execution":false,"model_access":false,"compile_ok":false,
            "files":source_entries}));
        let mut build_units=Vec::new();let mut link=vec!["-O3".to_owned(),"--offload-arch=gfx1151".to_owned()];
        for u in UNITS{
            let object=format!(r"C:\qa\obj\{u}.obj");link.push(object.clone());
            build_units.push(json!({"unit":u,"exit_code":0,"sha256":h(u.as_bytes()),
                "command":["-O3","--offload-arch=gfx1151","-std=c++17","-D_CRT_SECURE_NO_WARNINGS","-I.","-c",u,"-o",&object],
                "log_sha256":h(b"synthetic unit log"),"object_sha256":h(u.as_bytes()),"object_bytes":123}));
        }
        link.extend(["-lrocblas","-Xlinker",r"C:\HIP\lib\libhipblaslt.dll.a","-Xlinker","bcrypt.lib","-o",r"C:\qa\mte-hip-engine-wire3.exe"].map(str::to_owned));
        let build_sha=write_json(&run.join(BUILD_RECEIPT),&json!({"schema":"maxnova.ov59-wire3-hip-compile/1","wire_version":3,"cuda_tail_abi":2,
            "arch":"gfx1151","windows_sdk":"10.0.26100.0","source_manifest_sha256":source_sha,"dependency_manifest_sha256":dep_sha,
            "hipcc_sha256":compiler,"serial_compile":true,"gpu_execution":false,"model_access":false,"runtime_approved":false,
            "compile_ok":true,"units":UNITS,"units_receipt":build_units,"exe_name":EXE_NAME,"link_exit":0,"exe_sha256":exe.sha256,
            "exe_bytes":exe.bytes,"link_log_sha256":h(b"fixture link log"),"link_command":link,"started_utc":"2026-12-30T15:00:00Z","finished_utc":"2026-12-30T15:01:00Z","failure":null}));
        let mut files=deps.clone();for n in [EXE_NAME,BUILD_RECEIPT,SOURCE_MANIFEST,DEP_MANIFEST]{files.push(entry(&run,n));}
        let total=files.iter().map(|e|e.bytes).sum::<u64>();
        let runtime_sha=write_json(&run.join(RUNTIME_RECEIPT),&json!({"schema":"maxnova.ov59-wire3-runtime/1","wire_version":3,"cuda_tail_abi":2,
            "status":"compiled_staged_never_run","gpu_executed":false,"model_loaded":false,"driver_approved":false,"runtime_approved":false,
            "private_runtime_not_distribution_clearance":true,"source_manifest_sha256":source_sha,"dependency_manifest_sha256":dep_sha,
            "dependency_digest":dep_digest,"build_receipt_sha256":build_sha,"exe":exe,"companion":companion,"file_count":files.len(),"total_bytes":total,"files":files}));
        let model_dir=root.join("weights");fs::create_dir(&model_dir).unwrap();
        let first="fixture-00001-of-00002.gguf";let second="fixture-00002-of-00002.gguf";
        for n in [first,second]{fs::write(model_dir.join(n),gguf()).unwrap();}
        let model=model_dir.join(first);let model_mf=root.join("model-receipt.json");
        let model_sha=write_json(&model_mf,&json!({"schema":"maxnova-ov59-dual-model/3","wire_version":3,"cuda_tail_abi":2,
            "backend_exe_sha256":exe.sha256,"companion_dll_sha256":companion.sha256,"runtime_manifest_sha256":runtime_sha,
            "first_shard":first,"files":[entry(&model_dir,first),entry(&model_dir,second)]}));
        let pins=Pins{runtime_sha,build_sha,exe_sha:exe.sha256,exe_bytes:exe.bytes,source_sha,dep_sha,dep_digest,
            source_count:source_entries.len(),source_bytes,dep_count:deps.len(),dep_bytes,compiler_sha:compiler,native_patch_sha:patch,base_main_sha:main,
            prior_runtime_sha:prior,companion_sha:companion.sha256,companion_bytes:companion.bytes};
        Self{root,run,model,model_mf,model_sha,pins}
    }
    fn prepare(&self)->Result<DualLaunchPlanV3>{
        DualLaunchPlanV3::prepare_checked(&self.root,&self.run,&self.model,&self.model_mf,&self.model_sha,U,&AtomicBool::new(false),&self.pins)
    }
    fn rewrite_runtime<F:FnOnce(&mut Value)>(&mut self,f:F){
        let p=self.run.join(RUNTIME_RECEIPT);let mut v=read_json(&p);f(&mut v);
        // Test-only re-pin exactly the mutated manifest, so semantic rejects
        // are tested, not just the easily detected raw hash mismatch.
        self.pins.runtime_sha=write_json(&p,&v);
        let mut m=read_json(&self.model_mf);m["runtime_manifest_sha256"]=json!(self.pins.runtime_sha);
        self.model_sha=write_json(&self.model_mf,&m);
    }
    fn rewrite_build<F:FnOnce(&mut Value)>(&mut self,f:F){
        let p=self.run.join(BUILD_RECEIPT);let mut v=read_json(&p);f(&mut v);
        let build_sha=write_json(&p,&v);self.pins.build_sha=build_sha.clone();
        let new=entry(&self.run,BUILD_RECEIPT);
        self.rewrite_runtime(|r|{
            r["build_receipt_sha256"]=json!(build_sha);
            let files=r["files"].as_array_mut().unwrap();
            for e in files.iter_mut(){if e["path"]==BUILD_RECEIPT{*e=json!(new);}}
            let total=files.iter().map(|e|e["bytes"].as_u64().unwrap()).sum::<u64>();r["total_bytes"]=json!(total);
        });
    }
}
#[test] fn no_reviewed_hash_or_hardware_permission_can_be_invented(){
    let t=Fixture::new();
    assert!(Pins::reviewed().err().unwrap().to_string().contains("HOLD"));
    let err=DualLaunchPlanV3::prepare(&t.root,&t.run,&t.model,&t.model_mf,&t.model_sha,U,&AtomicBool::new(false)).err().unwrap();
    assert!(err.to_string().contains("HOLD"));
    assert!(!ABI3_NATIVE_REAL_HARDWARE_QUALIFIED);
    assert!(!t.root.join("strict-wire3-tmp").exists());
}
#[cfg(windows)]
#[test] fn actual_windows_dos_and_verbatim_ancestor_leases(){
    let t=Fixture::new();let mut l=Leases::default();
    let canonical=t.root.canonicalize().unwrap();
    assert!(canonical.to_string_lossy().starts_with(r"\\?\"));
    assert_eq!(l.dirs(&t.root).unwrap(),canonical);
    assert_eq!(l.dirs(&canonical).unwrap(),canonical);
    assert!(l.dirs.keys().all(|p|p.components().any(|c|matches!(c,Component::RootDir))));
    let m=canonical.join("runtime-wire3").join(RUNTIME_RECEIPT);
    assert!(l.file(&m,true).is_ok());
    // Windows denied delete sharing remains live; do not skip root or type checks.
    assert!(fs::rename(&t.run,t.root.join("must-not-move")).is_err());
}
#[test] fn exact_real_files_held_with_new_exe_and_model_receipts(){
    let t=Fixture::new();let plan=t.prepare().unwrap();
    assert_eq!(plan.runtime.file_name().unwrap(),"runtime-wire3");
    assert_eq!(plan.model,t.model.canonicalize().unwrap());
    assert_eq!(plan.model_digest,t.model_sha);
    let count=fs::read_dir(&t.root).unwrap().count();
    assert!(plan.command(4096,2048,1536,&EgpuTelemetry::default()).err().unwrap().to_string().contains("HOLD"));
    assert_eq!(fs::read_dir(&t.root).unwrap().count(),count);
}
#[test] fn exact_v3_rejects_old_labels_forged_approval_unknown_and_aliases(){
    for edit in ["wire2","abi3dll","gpu","approved","oldexe","duplicate","unknown","baddep","wrongcompanion"]{
        let mut t=Fixture::new();
        t.rewrite_runtime(|r|match edit{
            "wire2"=>r["wire_version"]=json!(2),
            "abi3dll"=>r["cuda_tail_abi"]=json!(3),
            "gpu"=>r["gpu_executed"]=json!(true),
            "approved"=>r["driver_approved"]=json!(true),
            "oldexe"=>r["exe"]["path"]=json!("mte-hip-engine.exe"),
            "duplicate"=>{let mut e=r["files"][0].clone();e["path"]=json!(e["path"].as_str().unwrap().to_ascii_uppercase());r["files"].as_array_mut().unwrap().push(e);},
            "unknown"=>r["pretend_quality_passed"]=json!(true),
            "baddep"=>r["dependency_digest"]=json!(h(b"other")),
            "wrongcompanion"=>r["companion"]["sha256"]=json!(h(b"not expected")),
            _=>unreachable!(),
        });
        assert!(t.prepare().is_err(),"{edit}");
    }
}
#[test] fn exact_v3_rejects_wrong_compile_stage_args_hash_exit_and_time(){
    for edit in ["compilefalse","unit_fail","source","sdk","old_wire","extra_flag","wrong_link","chronology"]{
        let mut t=Fixture::new();
        t.rewrite_build(|b|match edit{
            "compilefalse"=>b["compile_ok"]=json!(false),
            "unit_fail"=>b["units_receipt"][3]["exit_code"]=json!(1),
            "source"=>b["units_receipt"][0]["sha256"]=json!(h(b"wrong source")),
            "sdk"=>b["windows_sdk"]=json!("wrong"),
            "old_wire"=>b["wire_version"]=json!(2),
            "extra_flag"=>b["units_receipt"][1]["command"].as_array_mut().unwrap().push(json!("--unsafe")),
            "wrong_link"=>b["link_command"][26]=json!(r"C:\old\mte-hip-engine.exe"),
            "chronology"=>b["finished_utc"]=json!("2026-12-30T14:59:00Z"),
            _=>unreachable!(),
        });
        assert!(t.prepare().is_err(),"{edit}");
    }
}
#[test] fn exact_v3_detects_actual_tamper_extra_file_and_shard(){
    for what in [EXE_NAME,DLL_NAME,"other.dll",SOURCE_MANIFEST,DEP_MANIFEST,BUILD_RECEIPT,"unlisted.dll","model"]{
        let t=Fixture::new();
        if what=="unlisted.dll"{fs::write(t.run.join(what),b"foreign sentinel").unwrap();}
        else if what=="model"{fs::write(&t.model,b"bad model sentinel").unwrap();}
        else {fs::write(t.run.join(what),b"tampered sentinel").unwrap();}
        assert!(t.prepare().is_err(),"{what}");
        let path=if what=="model"{t.model.clone()}else{t.run.join(what)};assert!(path.is_file());
    }
}
#[cfg(unix)]
#[test] fn v3_symlink_and_hardlink_runtime_and_wrong_root_refused(){
    let t=Fixture::new();let outside=t.root.join("sentinel");let bytes=fs::read(t.run.join("other.dll")).unwrap();fs::write(&outside,&bytes).unwrap();
    fs::remove_file(t.run.join("other.dll")).unwrap();std::os::unix::fs::symlink(&outside,t.run.join("other.dll")).unwrap();
    assert!(t.prepare().is_err());fs::remove_file(t.run.join("other.dll")).unwrap();
    fs::hard_link(&outside,t.run.join("other.dll")).unwrap();assert!(t.prepare().is_err());
    assert_eq!(fs::read(outside).unwrap(),bytes);
    let wrong=t.root.join("runtime-v2");fs::create_dir(&wrong).unwrap();
    assert!(DualLaunchPlanV3::prepare_checked(&t.root,&wrong,&t.model,&t.model_mf,&t.model_sha,U,&AtomicBool::new(false),&t.pins).is_err());
}
#[test] fn v3_wrong_model_receipt_wire_companion_and_second_shard(){
    for edit in ["wrong_wire","wrong_dll","wrong_pinned_exe","wrong_shard"]{
        let mut t=Fixture::new();let mut m=read_json(&t.model_mf);
        match edit{"wrong_wire"=>m["wire_version"]=json!(2),"wrong_dll"=>m["companion_dll_sha256"]=json!(h(b"old")),"wrong_pinned_exe"=>m["backend_exe_sha256"]=json!(EXE_SHA),"wrong_shard"=>m["files"][1]["path"]=json!("../outside.gguf"),_=>unreachable!()}
        t.model_sha=write_json(&t.model_mf,&m);assert!(t.prepare().is_err(),"{edit}");
    }
}
#[cfg(target_os="linux")]
#[test]fn actual_wire3_persistent_worker_with_verified_cpu_fixture_plan(){
    let t=Fixture::new();let plan=Arc::new(t.prepare().unwrap());
    // Actual owned CPU child, not synthetic PE fixture execution. The
    // real launch method stays HOLD and cannot run test fixture as native.
    let mut c=Command::new("/bin/sh");
    c.arg("-c").arg(format!(r#"echo 'MTE_READY V6_DUAL 3 {U} 8192 29 11 2147483648 1073741824'; while IFS= read -r q; do set -- $q; [ "$1" = GENV3 ] || exit 10; echo "TOKV3 $2 $3 19"; echo "TOKV3 $2 $3 8"; echo "DONEV3 $2 $3 2 2.5 4.7 draft_prop=0 draft_acc=0 spec_rounds=0 mode=t1_greedy tail_forward=2 tail_async=0 tail_pos=3 free_bytes=2147483648 uuid={U} split=29 tail=11"; done"#));
    let session=StdioSession::start_v3_cpu_fixture(c,8192,U,1536,Duration::from_secs(2)).unwrap();
    let ready=session.dual_ready.clone().unwrap();
    let w=StrictDualWorkerV3::from_verified_session(plan,session,ready,8192,1536);
    let x=w.status();assert_eq!(x["native_hardware_qualified"],false);assert_eq!(x["native_terminal_verified"],false);
    for marker in [12,13]{
        let req=GenRequest{prompt_ids:vec![47,marker],max_tokens:2,enable_thinking:false,..Default::default()};
        let mut tokens=vec![];let r=w.generate(&req,&AtomicBool::new(false),|x|{tokens.push(x);Ok(())}).unwrap();
        assert_eq!(tokens,[19,8]);assert_eq!(r.receipt.generated,2);assert_eq!(r.finish,"length");
        let s=w.status();assert_eq!(s["native_ready"],true);assert_eq!(s["native_terminal_verified"],true);
        assert_eq!(s["native_hardware_qualified"],false);assert_eq!(s["runtime_manifest_sha256"],t.pins.runtime_sha);
    }
    w.stop_checked().unwrap();assert!(!w.alive());assert_eq!(w.status()["historical_terminal_verified"],true);
}
#[test]
#[ignore="explicit actual frozen private Windows build input directory: MAXNOVA_WIRE3_BUILD_INPUTS"]
fn actual_build_input_manifests_match_source_and_dependency_pins(){
    let p=PathBuf::from(std::env::var_os("MAXNOVA_WIRE3_BUILD_INPUTS").expect("explicit build input fixture directory"));
    let sbytes=fs::read(p.join(SOURCE_MANIFEST)).unwrap();let dbytes=fs::read(p.join(DEP_MANIFEST)).unwrap();
    assert_eq!(h(&sbytes),SOURCE_SHA);assert_eq!(h(&dbytes),DEP_SHA);
    let s:SourceManifest=serde_json::from_slice(&sbytes).unwrap();let d:DependencyManifest=serde_json::from_slice(&dbytes).unwrap();
    // Actual source/input identities, intentionally no claim of output pin.
    let pins=Pins{runtime_sha:h(b"NOT A REVIEWED BUILD"),build_sha:h(b"NOT BUILT"),exe_sha:h(b"NOT AN EXE"),exe_bytes:1,
        source_sha:SOURCE_SHA.into(),dep_sha:DEP_SHA.into(),dep_digest:DEP_DIGEST.into(),source_count:141,source_bytes:4_039_697,
        dep_count:260,dep_bytes:735_802_092,compiler_sha:COMPILER_SHA.into(),native_patch_sha:NATIVE_PATCH_SHA.into(),
        base_main_sha:BASE_MAIN_SHA.into(),prior_runtime_sha:RUNTIME_SHA.into(),companion_sha:DLL_SHA.into(),companion_bytes:DLL_BYTES};
    assert_eq!(validate_source(&s,&pins).unwrap().len(),18);validate_dependencies(&d,&pins).unwrap();
    for f in s.files{let b=fs::read(p.join("source-wire3").join(&f.path)).unwrap();assert_eq!(b.len()as u64,f.bytes);assert_eq!(h(&b),f.sha256);}
    assert!(REVIEWED_BUILD.is_none());
}
