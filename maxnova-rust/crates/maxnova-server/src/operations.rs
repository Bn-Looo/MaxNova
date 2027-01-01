//! Bounded in-memory receipts for async operations, not a success cache. Pending work is never
//! evicted. Following a restart an unknown receipt is unknown, never implicitly "done".
use std::{collections::VecDeque, future::Future, sync::Arc};
use parking_lot::Mutex;
use serde_json::{json,Value};
use crate::backend::BackendError;
#[derive(Clone, Default)]
pub struct Operations(Arc<Mutex<VecDeque<Entry>>>);
struct Entry {id:String,state:&'static str,error:Option<String>}
impl Operations {
    pub fn start<F>(&self, op:F) -> Result<String,BackendError> where F:Future<Output=anyhow::Result<()>>+Send+'static {
        let id=uuid::Uuid::new_v4().simple().to_string();
        {
            let mut q=self.0.lock();
            if q.len()>=64 {let Some(i)=q.iter().position(|x|matches!(x.state,"succeeded"|"failed")) else {return Err(BackendError::new(429,"too many pending operations"));}; q.remove(i);}
            q.push_back(Entry{id:id.clone(),state:"queued",error:None});
        }
        let store=self.clone();let key=id.clone();
        tokio::spawn(async move{
            if let Some(e)=store.0.lock().iter_mut().find(|e|e.id==key){e.state="running";}
            let outcome=match tokio::spawn(op).await {Ok(r)=>r,Err(e)=>Err(anyhow::anyhow!("operation terminated: {e}"))};
            if let Some(e)=store.0.lock().iter_mut().find(|e|e.id==key){
                match outcome {Ok(())=>e.state="succeeded",Err(err)=>{e.state="failed";e.error=Some(err.to_string());}}
            };
        });
        Ok(id)
    }
    pub fn status(&self,id:&str)->Result<Value,BackendError> {
        self.0.lock().iter().find(|e|e.id==id).map(|e|json!({"operation_id":e.id,"state":e.state,"error":e.error})).ok_or_else(||BackendError::not_found("unknown/expired operation"))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[tokio::test]
    async fn receipts_are_real_and_pending_work_is_not_evicted(){
        let ops=Operations::default();let ok=ops.start(async{Ok(())}).unwrap();let bad=ops.start(async{anyhow::bail!("test refusal")}).unwrap();
        let mut done=false;for _ in 0..200 {tokio::task::yield_now().await;if ops.status(&ok).unwrap()["state"]=="succeeded" && ops.status(&bad).unwrap()["state"]=="failed"{done=true;break}}
        assert!(done);assert_eq!(ops.status(&bad).unwrap()["error"],"test refusal");
        assert_eq!(ops.status("not-found").unwrap_err().status,404);
        for _ in 0..64 {ops.start(std::future::pending()).unwrap();}
        assert_eq!(ops.start(std::future::pending()).unwrap_err().status,429);
    }
}
