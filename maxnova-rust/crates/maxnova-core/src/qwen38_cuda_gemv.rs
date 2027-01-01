//! Compile-only SM120 BF16 GEMV device building block for the actual
//! Qwen3.8 text matrix layout. No kernel launch, GPU allocation, runtime
//! routing/admission or quality claim. CPU fixtures exercise lane math and
//! exact launch/buffer arithmetic; ptxas assembly evidence is independent.
use crate::qwen38_shape_adapter::expected_tensor_shapes;
use anyhow::{ensure,Context,Result};
use serde::Serialize;

pub const PTX: &str=include_str!("qwen38_bf16_gemv_sm120.ptx");
pub const KERNEL_ENTRY:&str="qwen38_bf16_gemv_v1";
const MAX_ROWS:u32=248320;
const MAX_COLS:u32=17408;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct DeviceSpan{pub address:u64,pub bytes:u64}
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct GemvLaunch{
    pub entry:&'static str,pub grid_x:u32,pub block_x:u32,pub rows:u32,pub cols:u32,
    pub weight_bytes:u64,pub activation_bytes:u64,pub output_bytes:u64,pub receipt_bytes:u64,
    pub stage:&'static str,pub loadable:bool,
}
/// This maps only the *actual* 497 main-text projection/head matrices.
/// Embedding is row-gather, not matrix multiply. Vision/MTP/other families
/// (including qwen4exp) never use this selector.
pub fn tensor_geometry(name:&str)->Result<(u32,u32)>{
    ensure!(name=="lm_head.weight" || name.starts_with("model.language_model.layers."),
        "not a main-text projection");
    let shapes=expected_tensor_shapes();
    let dims=shapes.get(name).context("not a recognized Qwen3.8 tensor")?;
    ensure!(dims.len()==2,"not a matrix");
    let r=u32::try_from(dims[0])?;let c=u32::try_from(dims[1])?;
    dimensions(r,c)?;
    Ok((r,c))
}
fn dimensions(rows:u32,cols:u32)->Result<(u64,u64,u64)>{
    ensure!((1..=MAX_ROWS).contains(&rows)&&(1..=MAX_COLS).contains(&cols)&&cols%8==0,
        "unqualified vector-row shape");
    Ok((u64::from(rows)*u64::from(cols)*2,u64::from(cols)*4,u64::from(rows)*4))
}
/// Host-side span arithmetic only. Actual CUDA allocation/context identity
/// MUST also be checked before launch; addresses here are not proof of
/// ownership. Receipt must be separately zeroed, stream synchronized, and
/// read back. The public model route remains disabled.
pub fn plan(rows:u32,cols:u32,w:DeviceSpan,x:DeviceSpan,y:DeviceSpan,receipt:DeviceSpan)->Result<GemvLaunch>{
    let (wb,xb,yb)=dimensions(rows,cols)?;
    let mut bounds=Vec::new();
    for (span,used,align) in [(w,wb,16),(x,xb,16),(y,yb,4),(receipt,8,4)]{
        ensure!(span.address!=0 && span.address%align==0 && span.bytes>=used,
            "invalid alignment or insufficient device span");
        let end=span.address.checked_add(used).context("device address overflow")?;
        // Also reject a claimed allocation extent that itself wraps.
        ensure!(span.address.checked_add(span.bytes).is_some(),"device allocation extent overflow");
        bounds.push((span.address,end));
    }
    bounds.sort_unstable();
    ensure!(bounds.windows(2).all(|p|p[0].1<=p[1].0),"overlapping device buffers");
    Ok(GemvLaunch{entry:KERNEL_ENTRY,grid_x:rows.div_ceil(4),block_x:128,rows,cols,
        weight_bytes:wb,activation_bytes:xb,output_bytes:yb,receipt_bytes:8,
        stage:"sm120_device_codegen_only",loadable:false})
}
/// Completion receipt check *after* actual driver error and stream-success
/// checks/readback. A launch call/error-code success is not inference success.
pub fn require_receipt(rows:u32,completed:u32,nonfinite:u32)->Result<()>{
    ensure!((1..=MAX_ROWS).contains(&rows)&&completed==rows&&nonfinite==0,
        "device rows incomplete or nonfinite");
    Ok(())
}

#[cfg(test)]
mod tests{
    use super::*;
    fn span(address:u64,bytes:u64)->DeviceSpan{DeviceSpan{address,bytes}}
    #[test]
    fn every_official_matrix_projection_has_qualified_vector_shape(){
        let all=expected_tensor_shapes();
        let mut n=0;
        for (name,dims) in all {
            if (name=="lm_head.weight"||name.starts_with("model.language_model.layers."))&&dims.len()==2{
                assert_eq!(tensor_geometry(&name).unwrap(),(dims[0] as u32,dims[1] as u32));
                n+=1;
            }
        }
        assert_eq!(n,497);
        assert_eq!(tensor_geometry("model.language_model.layers.3.self_attn.q_proj.weight").unwrap(),(12288,5120));
        assert_eq!(tensor_geometry("lm_head.weight").unwrap(),(248320,5120));
        assert!(tensor_geometry("model.language_model.embed_tokens.weight").is_err());
        assert!(tensor_geometry("model.visual.patch_embed.proj.weight").is_err());
        assert!(tensor_geometry("mtp.fc.weight").is_err());
    }
    #[test]
    fn exact_buffer_geometry_rejects_overlap_tail_and_wrapped_extents(){
        let (r,c)=(248320,5120);
        let (wb,xb,yb)=dimensions(r,c).unwrap();
        let w=span(0x1000,wb);let x=span(0x1_0000_0000,xb);
        let y=span(0x1_1000_0000,yb);let rc=span(0x1_2000_0000,8);
        let p=plan(r,c,w,x,y,rc).unwrap();
        assert_eq!(p.grid_x,62080);assert_eq!(p.block_x,128);
        assert_eq!(p.weight_bytes,2_542_796_800);
        assert!(!p.loadable);
        assert!(plan(r,c,span(w.address,wb-1),x,y,rc).is_err());
        assert!(plan(r,c,span(w.address+2,wb),x,y,rc).is_err());
        assert!(plan(r,c,w,span(w.address+16,xb),y,rc).is_err());
        assert!(plan(r,c,w,x,y,span(y.address+4,8)).is_err());
        assert!(plan(r,c,span(u64::MAX-15,wb),x,y,rc).is_err());
        assert!(plan(r,c-1,w,x,y,rc).is_err());
        assert!(plan(0,c,w,x,y,rc).is_err());
        assert!(require_receipt(r,r-1,0).is_err());
        assert!(require_receipt(r,r-1,1).is_err());
        assert!(require_receipt(r,r,1).is_err());
        assert!(require_receipt(r,r,0).is_ok());
    }

    // CPU semantic fixture *of the vector-lane arithmetic*, not execution
    // of PTX. It uses real BF16 bits, F32 FMA and XOR-warp reduction, whereas
    // the independent oracle accumulates scalar F64 directly in row order.
    fn cpu_vector_rows(weight:&[u16],x:&[f32],rows:usize,cols:usize)->(Vec<f32>,u32,u32){
        let mut out=vec![f32::NAN;rows];let mut good=0;let mut bad=0;
        for block in 0..rows.div_ceil(4) {
            for warp in 0..4 {
                let row=block*4+warp;if row>=rows{continue;}
                let mut lanes=[0f32;32];
                for lane in 0..32 {
                    let mut col=lane*8;
                    while col<cols {
                        for i in 0..8 {
                            let bf=weight[row*cols+col+i];
                            let f=f32::from_bits(u32::from(bf)<<16);
                            lanes[lane]=f.mul_add(x[col+i],lanes[lane]);
                        }
                        col+=256;
                    }
                }
                for step in [16,8,4,2,1] {
                    let old=lanes;
                    for i in 0..32{lanes[i]=old[i]+old[i^step];}
                }
                if lanes[0].is_finite(){out[row]=lanes[0];good+=1;}else{bad+=1;}
            }
        }
        (out,good,bad)
    }
    #[test]
    fn vectorized_lane_math_handles_partial_warp_rows_and_column_vector_groups(){
        let mut max=0f64;
        for c in [8,24,248,256,264,5120,6144,17408]{
            let rows=7usize;
            let w=(0..rows*c).map(|j|{let f=((j.wrapping_mul(47).wrapping_add(j/79)%511) as f32-255.)/2048.;
                (f.to_bits()>>16) as u16}).collect::<Vec<_>>();
            let x=(0..c).map(|j|((j*11%499) as f32-249.)/1024.).collect::<Vec<_>>();
            let (out,ok,bad)=cpu_vector_rows(&w,&x,rows,c);
            require_receipt(rows as u32,ok,bad).unwrap();
            for (r,y) in out.iter().enumerate(){
                let oracle=w[r*c..(r+1)*c].iter().zip(&x).map(|(bf,v)|
                    f64::from(f32::from_bits(u32::from(*bf)<<16))*f64::from(*v)).sum::<f64>();
                max=max.max((f64::from(*y)-oracle).abs());
            }
        }
        assert!(max<1e-4,"F32 lane semantic error {max:e}");
        println!("CPU semantic vector rows 7 x 8 shapes, max_abs={max:e}; PTX NOT executed");
        let mut w=vec![0x3f80u16;3*24];w[24]=0x7fc0;
        let (_,ok,bad)=cpu_vector_rows(&w,&vec![1.;24],3,24);
        assert_eq!((ok,bad),(2,1));assert!(require_receipt(3,ok,bad).is_err());
    }
}
