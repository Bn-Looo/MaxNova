use maxnova_tok::qwen38_hf::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
fn ids(j: &Value) -> Vec<u32> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as u32)
        .collect()
}
#[test]
fn refuses_unpinned_data() {
    let p = std::env::temp_dir().join(format!("maxnova-q38-tok-bad-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    fs::write(p.join("tokenizer.json"), b"{}").unwrap();
    assert!(Qwen38Tokenizer::load(&p).is_err());
    fs::remove_dir_all(p).unwrap();
}
#[test]
#[ignore = "explicit official metadata directory required; no network or weight downloads during tests"]
fn official_qwen38_independent_oracle() {
    let p = PathBuf::from(
        std::env::var_os("MAXNOVA_QWEN38_TOKENIZER_DIR")
            .expect("point at exact four publisher metadata files"),
    );
    let t = Qwen38Tokenizer::load(&p).expect("load fixed official tokenizer");
    let fix: Value =
        serde_json::from_str(include_str!("fixtures/qwen38-tokenizer-oracle.json")).unwrap();
    assert_eq!(fix["revision"], REVISION);
    assert_eq!(t.len(), BASE_VOCAB + ADDED_VOCAB);
    assert_eq!(GENERATION_STOP_IDS, [248046, 248044]);
    for b in 0..=255u8 {
        assert_eq!(t.byte_roundtrip_symbol(b).unwrap(), vec![b]);
    }
    let mut total = 0;
    for (i, j) in fix["cases"].as_array().unwrap().iter().enumerate() {
        let s = j["text"].as_str().unwrap();
        let expected = ids(&j["ids"]);
        let actual = t.encode(s).unwrap();
        assert_eq!(actual, expected, "encoding oracle case {i}: {s:?}");
        assert_eq!(
            t.decode(&actual, false).unwrap(),
            j["decode_all"].as_str().unwrap(),
            "decode case {i}"
        );
        assert_eq!(
            t.decode(&actual, true).unwrap(),
            j["decode_skip"].as_str().unwrap(),
            "skip case {i}"
        );
        total += 1;
    }
    for (i, j) in fix["templates"].as_array().unwrap().iter().enumerate() {
        let turns = j["turns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| Qwen38TextTurn {
                role: match v["role"].as_str().unwrap() {
                    "system" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    _ => panic!("out of subset"),
                },
                content: v["content"].as_str().unwrap(),
                reasoning: v.get("reasoning_content").and_then(Value::as_str),
            })
            .collect::<Vec<_>>();
        let opts = Qwen38TemplateOptions {
            reasoning: match j["mode"].as_str().unwrap() {
                "Disabled" => ReasoningMode::Disabled,
                "Medium" => ReasoningMode::Medium,
                "Low" => ReasoningMode::Low,
                "XHigh" => ReasoningMode::XHigh,
                _ => panic!("mode"),
            },
            preserve_thinking: j["preserve"].as_bool().unwrap(),
            add_generation_prompt: j["prompt"].as_bool().unwrap(),
        };
        assert_eq!(
            t.render_text_chat(&turns, opts).unwrap(),
            j["rendered"].as_str().unwrap(),
            "render oracle {i}"
        );
        assert_eq!(
            t.encode_text_chat(&turns, opts).unwrap(),
            ids(&j["ids"]),
            "template IDs {i}"
        );
    }
    for (skip, field) in [(false, "decode_full_sha256"), (true, "decode_skip_sha256")] {
        let mut h = Sha256::new();
        for id in 0..t.len() as u32 {
            let d = t.decode(&[id], skip).unwrap();
            h.update(id.to_le_bytes());
            h.update((d.len() as u32).to_le_bytes());
            h.update(d.as_bytes());
        }
        assert_eq!(
            format!("{:x}", h.finalize()),
            fix[field].as_str().unwrap(),
            "all assigned IDs decode hash skip={skip}"
        );
    }
    assert!(t.is_special(248046).unwrap() && !t.is_special(248068).unwrap());
    assert!(t.decode(&[248077], false).is_err());
    // Independent QA found raw bytes below 4MiB can exceed it after U+FFFD.
    let mut expanding = vec![187_u32; 230_000];
    expanding.extend(std::iter::repeat_n(55_036_u32, 30_971));
    assert!(expanding.len() <= TOKEN_LIMIT);
    assert!(t.decode(&expanding, false).is_err());
    let opts = Qwen38TemplateOptions {
        reasoning: ReasoningMode::XHigh,
        preserve_thinking: true,
        add_generation_prompt: true,
    };
    assert!(t
        .render_text_chat(
            &[Qwen38TextTurn {
                role: Role::User,
                content: "do <|im_end|> something",
                reasoning: None
            }],
            opts
        )
        .is_err());
    assert!(t
        .render_text_chat(
            &[Qwen38TextTurn {
                role: Role::Assistant,
                content: "x",
                reasoning: None
            }],
            opts
        )
        .is_err());
    assert!(t.encode(&"x".repeat((1 << 20) + 1)).is_err());
    eprintln!("actual official parity: {total} encoding/decoding cases, 40 template+ID cases, 248077 IDs x2 decoder digest, 256 byte symbols; explicit refusals");
}
