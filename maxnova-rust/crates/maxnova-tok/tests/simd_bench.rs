use maxnova_tok::{ByteAlphabet, Tokenizer, VocabData};
use std::time::Instant;

fn build_bench_tokenizer() -> Tokenizer {
    let alpha = ByteAlphabet::new();
    let mut tokens: Vec<String> = Vec::with_capacity(512);
    let mut token_types: Vec<i32> = Vec::with_capacity(512);

    // 0..256: all single-byte GPT-2 symbols
    for b in 0u16..=255u16 {
        tokens.push(alpha.encode_bytes(&[b as u8]));
        token_types.push(1);
    }

    // Add common multi-byte words and CJK/code pieces via merges
    let mut merges = Vec::new();
    let mut add_pair = |a: &str, b: &str| {
        let mut ab = String::with_capacity(a.len() + b.len());
        ab.push_str(a);
        ab.push_str(b);
        if !tokens.contains(&ab) {
            tokens.push(ab.clone());
            token_types.push(1);
            merges.push(format!("{a} {b}"));
        }
    };

    // Build realistic multi-step ASCII/code merges
    add_pair("f", "n");
    add_pair("fn", " ");
    add_pair("r", "e");
    add_pair("re", "t");
    add_pair("ret", "u");
    add_pair("retu", "r");
    add_pair("retur", "n");
    add_pair("p", "u");
    add_pair("pu", "b");
    add_pair("l", "e");
    add_pair("le", "t");
    add_pair("i", "n");
    add_pair("in", "t");
    add_pair("t", "h");
    add_pair("th", "e");
    add_pair("Ġ", "t");
    add_pair("Ġt", "h");
    add_pair("Ġth", "e");
    add_pair("Ġ", "i");
    add_pair("Ġi", "n");
    add_pair("Ġ", "f");
    add_pair("Ġf", "o");
    add_pair("Ġfo", "r");
    add_pair("s", "t");
    add_pair("st", "r");
    add_pair("c", "o");
    add_pair("co", "n");
    add_pair("con", "s");
    add_pair("cons", "t");

    // Special tokens
    let eos_id = tokens.len() as u32;
    tokens.push("<|im_end|>".to_string());
    token_types.push(3);
    tokens.push("<|im_start|>".to_string());
    token_types.push(3);
    tokens.push("<|endoftext|>".to_string());
    token_types.push(3);

    Tokenizer::from_vocab_data(VocabData {
        tokens,
        token_types,
        merges,
        bos_token_id: None,
        eos_token_id: Some(eos_id),
        pad_token_id: Some(eos_id),
        pre_tokenizer: Some("qwen4".to_string()),
        chat_template: None,
        has_embedded_vision: false,
        ..Default::default()
    })
}

#[test]
fn simd_bpe_parity_and_bench() {
    let tok = build_bench_tokenizer();
    let sample_en = "The quick brown fox jumps over the lazy dog in the forest for const return int let pub fn ";
    let sample_zh = "人工智能推理引擎需要在本地显卡上同时保证输出质量、结构化约束与极致的吞吐速度。";
    let sample_code = "pub fn compute(x: i32, y: i32) -> i32 { let mut acc = 0; for i in 0..x { acc += i * y; } return acc; }\n";
    let sample_special = "<|im_start|>user\n你好，请返回 const int<|im_end|><|im_start|>assistant\n";

    // 1. Exact byte-for-byte round-trip parity across zh / en / code / special
    for (name, s) in [
        ("en", sample_en),
        ("zh", sample_zh),
        ("code", sample_code),
        ("special", sample_special),
    ] {
        let ids = tok.encode_with_options(s, None);
        let decoded = tok.decode_with_options(&ids, false);
        assert_eq!(decoded, s, "round-trip mismatch on {name}");
    }

    // 2. Parallel batch vs serial exact token-ID parity
    let mut batch: Vec<String> = Vec::new();
    for i in 0..16 {
        batch.push(format!("// block {i}\n{}{}{}{}", sample_en.repeat(8), sample_zh.repeat(4), sample_code.repeat(8), sample_special));
    }
    let refs: Vec<&str> = batch.iter().map(|s| s.as_str()).collect();
    let serial: Vec<Vec<u32>> = refs.iter().map(|s| tok.encode_with_options(s, None)).collect();
    let parallel = tok.encode_batch_parallel(&refs);
    assert_eq!(serial, parallel, "parallel batch token IDs diverged from serial");

    // 3. Throughput benchmark (bypassing LRU cache via encode_with_options for true cold BPE speed)
    let total_bytes: usize = refs.iter().map(|s| s.len()).sum();
    let iters = 20usize;
    let t0 = Instant::now();
    let mut total_toks = 0usize;
    for _ in 0..iters {
        for &s in &refs {
            let ids = tok.encode_with_options(s, None);
            total_toks += ids.len();
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let mb_s = ((total_bytes * iters) as f64 / (1024.0 * 1024.0)) / dt;
    let ktok_s = (total_toks as f64 / 1000.0) / dt;

    let t1 = Instant::now();
    let mut par_toks = 0usize;
    for _ in 0..iters {
        let out = tok.encode_batch_parallel(&refs);
        par_toks += out.iter().map(|v| v.len()).sum::<usize>();
    }
    let dt_par = t1.elapsed().as_secs_f64();
    let mb_s_par = ((total_bytes * iters) as f64 / (1024.0 * 1024.0)) / dt_par;
    assert_eq!(total_toks, par_toks);

    eprintln!(
        "[maxnova-tok bench] cold_serial={:.2} MiB/s ({:.1} ktok/s), batch_parallel={:.2} MiB/s, bytes={}x{}, toks={}",
        mb_s, ktok_s, mb_s_par, total_bytes, iters, total_toks
    );
}
